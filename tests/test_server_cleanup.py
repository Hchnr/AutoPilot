"""Process-group cleanup must not mistake unknown permissions for success."""

import os
import signal
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from autopilot.verifier import server as server_module
from autopilot.verifier.server import ServerHandle


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin zombie process-group behavior")
def test_exited_group_leader_is_reaped_before_darwin_probe():
    handle = ServerHandle(sys.executable, ["-c", "pass"], isolate_process_group=True)
    handle.start()
    proc = handle._proc
    assert proc is not None
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = subprocess.run(
                ["/bin/ps", "-p", str(proc.pid), "-o", "stat="],
                capture_output=True, text=True, check=False,
            ).stdout.strip()
            if status.startswith("Z"):
                break
            time.sleep(0.01)
        else:
            pytest.fail("isolated test process did not become a zombie")
        try:
            os.killpg(proc.pid, 0)
        except PermissionError:
            pass
        else:
            pytest.skip("this Darwin kernel does not deny probes of zombie-only groups")
        # The leader remains unreaped when stop first signals its group.
        handle.stop()
        assert proc.poll() is not None
        assert handle._group_stopped
        handle.stop()
    finally:
        # This process was created only for this test, and remains our child.
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)


def _mock_handle(monkeypatch, probe):
    handle = ServerHandle("unused", [], isolate_process_group=True)
    proc = Mock(pid=12345)
    handle._proc = proc
    calls = []

    def killpg(pgid, signum):
        calls.append((pgid, signum))
        if signum != 0:
            raise PermissionError("signal denied")
        if isinstance(probe, BaseException):
            raise probe
        return probe

    monkeypatch.setattr(server_module.sys, "platform", "darwin")
    monkeypatch.setattr(server_module.os, "killpg", killpg)
    return handle, proc, calls


def test_darwin_permission_error_is_ignored_only_after_group_disappears(monkeypatch):
    handle, proc, calls = _mock_handle(monkeypatch, ProcessLookupError())
    handle._signal_group(signal.SIGKILL)
    proc.poll.assert_called_once_with()
    assert calls == [(12345, signal.SIGKILL), (12345, 0)]


@pytest.mark.parametrize("probe", [None, OSError("probe failed"), PermissionError("probe denied")])
def test_darwin_group_probe_never_hides_live_or_unknown_group(monkeypatch, probe):
    handle, _proc, calls = _mock_handle(monkeypatch, probe)
    with pytest.raises(PermissionError, match="signal denied"):
        handle._signal_group(signal.SIGKILL)
    assert calls[0] == (12345, signal.SIGKILL)
    assert all(call == (12345, 0) for call in calls[1:])
    assert len(calls) >= 2


def test_non_darwin_permission_error_remains_an_error(monkeypatch):
    handle, proc, calls = _mock_handle(monkeypatch, ProcessLookupError())
    monkeypatch.setattr(server_module.sys, "platform", "linux")
    with pytest.raises(PermissionError, match="signal denied"):
        handle._signal_group(signal.SIGTERM)
    assert calls == [(12345, signal.SIGTERM)]
    proc.poll.assert_not_called()
