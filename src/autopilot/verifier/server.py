"""Launch and health-check an inference server process for verification."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import IO

from autopilot.verifier.plan_mapper import VerifyError


def _darwin_wait_for_group_disappearance(proc: subprocess.Popen[bytes]) -> bool:
    """Confirm group disappearance after Darwin reports EPERM for zombies."""
    # Reap our direct child if it has exited. Descendants are reaped by their
    # own parent or the OS; do not infer their state from an incomplete listing.
    proc.poll()
    deadline = time.monotonic() + 0.5
    while True:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        except OSError:
            return False
        else:
            # A signalable group may still contain live processes.
            return False


class ServerHandle:
    """A started inference server process with a readiness gate."""

    def __init__(
        self,
        binary: str,
        args: list[str],
        *,
        ready_timeout: float = 120.0,
        label: str = "llama-server",
        isolate_process_group: bool = False,
    ) -> None:
        self._binary = binary
        self._args = args
        self._ready_timeout = ready_timeout
        self._label = label
        self._isolate_process_group = isolate_process_group and os.name == "posix"
        self._group_stopped = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        # stderr goes to a temp file, never a pipe: nothing drains a pipe
        # between readiness and shutdown, so a long/heavy run fills the 64KB
        # kernel buffer and llama-server blocks on its own log writes (the
        # whole run then hangs). A file cannot fill, and we can still read the
        # tail on a startup crash.
        self._stderr: IO[bytes] | None = None
        for i, arg in enumerate(args):
            if arg == "--port":
                self._port = int(args[i + 1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def start(self) -> None:
        self._stderr = tempfile.TemporaryFile()
        try:
            self._proc = subprocess.Popen(
                [self._binary, *self._args],
                stdout=subprocess.DEVNULL,
                stderr=self._stderr,
                start_new_session=self._isolate_process_group,
            )
        except FileNotFoundError as e:
            self._stderr.close()
            self._stderr = None
            raise VerifyError(
                f"{self._label} binary not found: {self._binary!r}. Install the"
                " backend (e.g. `brew install llama.cpp` or `pip install vllm`) or"
                " pass its path via --binary"
            ) from e

    def _stderr_tail(self, limit: int = 2000) -> str:
        if self._stderr is None:
            return ""
        try:
            self._stderr.seek(0)
            return self._stderr.read().decode(errors="replace")[-limit:]
        except (OSError, ValueError):
            return ""

    def wait_ready(self) -> None:
        """Block until /health returns 200 or the server dies/times out.

        Model loading (especially from cold disk) can take a while; the
        timeout only covers the load, not the benchmark itself.
        """
        assert self._proc is not None
        deadline = time.monotonic() + self._ready_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr = self._stderr_tail()
                raise VerifyError(
                    f"{self._label} exited during startup (code {self._proc.returncode})."
                    f" Last stderr:\n{stderr}"
                )
            try:
                with urllib.request.urlopen(
                    f"{self.base_url}/health", timeout=2.0
                ) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.25)
        self.stop()
        raise VerifyError(
            f"{self._label} did not become healthy within {self._ready_timeout:.0f}s"
            " (model load too slow or stuck)"
        )

    def _signal_group(self, signum: int) -> None:
        assert self._proc is not None
        try:
            os.killpg(self._proc.pid, signum)
        except ProcessLookupError:
            pass
        except PermissionError:
            # Darwin can return EPERM when all group members are zombies.
            # Ignore it only after the kernel confirms the group is gone.
            if sys.platform != "darwin" or not _darwin_wait_for_group_disappearance(self._proc):
                raise

    def stop(self) -> None:
        if self._proc is not None:
            if self._isolate_process_group and not self._group_stopped:
                self._signal_group(signal.SIGTERM)
            elif not self._isolate_process_group and self._proc.poll() is None:
                self._proc.terminate()
            if self._proc.poll() is None:
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if not self._isolate_process_group:
                        self._proc.kill()
                    else:
                        self._signal_group(signal.SIGKILL)
                    self._proc.wait(timeout=10)
            if self._isolate_process_group and not self._group_stopped:
                # The entrypoint can exit before its children. Clean any
                # processes left in the isolated group after it terminates.
                self._signal_group(signal.SIGKILL)
                self._group_stopped = True
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None


class ServerPool:
    """A group of inference server replicas, one process each, started together.

    Start/readiness failures tear down every process already launched so a
    partially started plan never leaves stray servers behind.
    """

    def __init__(self, handles: list[ServerHandle]) -> None:
        if not handles:
            raise VerifyError("no servers to launch")
        self._handles = handles

    @property
    def base_urls(self) -> list[str]:
        return [h.base_url for h in self._handles]

    @property
    def replicas(self) -> int:
        return len(self._handles)

    def start(self) -> None:
        try:
            for handle in self._handles:
                handle.start()
        except Exception:
            self.stop()
            raise

    def wait_ready(self) -> None:
        try:
            for handle in self._handles:
                handle.wait_ready()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        for handle in self._handles:
            handle.stop()
