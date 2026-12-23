"""Launch and health-check a llama-server process for verification."""

import subprocess
import time
import urllib.error
import urllib.request

from autopilot.verifier.plan_mapper import VerifyError


class ServerHandle:
    """A started llama-server process with a readiness gate."""

    def __init__(self, binary: str, args: list[str], *, ready_timeout: float = 120.0) -> None:
        self._binary = binary
        self._args = args
        self._ready_timeout = ready_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        for i, arg in enumerate(args):
            if arg == "--port":
                self._port = int(args[i + 1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def start(self) -> None:
        try:
            self._proc = subprocess.Popen(
                [self._binary, *self._args],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as e:
            raise VerifyError(
                f"llama-server binary not found: {self._binary!r}. Install llama.cpp"
                " (e.g. `brew install llama.cpp` or build from source) and pass its"
                " path via --binary"
            ) from e

    def wait_ready(self) -> None:
        """Block until /health returns 200 or the server dies/times out.

        Model loading (especially from cold disk) can take a while; the
        timeout only covers the load, not the benchmark itself.
        """
        assert self._proc is not None
        deadline = time.monotonic() + self._ready_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr = ""
                if self._proc.stderr is not None:
                    stderr = self._proc.stderr.read().decode(errors="replace")[-2000:]
                raise VerifyError(
                    f"llama-server exited during startup (code {self._proc.returncode})."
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
            f"llama-server did not become healthy within {self._ready_timeout:.0f}s"
            " (model load too slow or stuck)"
        )

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=10)
