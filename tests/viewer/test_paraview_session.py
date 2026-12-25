"""Tests for the viewer-owned local ParaView data API."""

from __future__ import annotations

import errno
import socket
import sys
import time
from pathlib import Path
from subprocess import PIPE, Popen
from urllib import request

import pytest

from plaid.cli import paraview_plugin
from plaid.viewer import paraview_session


def test_open_dataset_serves_selected_path_on_actual_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "selected"
    dataset.mkdir()
    launched: list[tuple[int, dict[str, str]]] = []

    def launch(port: int, options: dict[str, str], **_: object) -> Popen[bytes]:
        """Capture the API port and source options passed to ParaView.

        Args:
            port: Port of the viewer-owned data API.
            options: ParaView source settings, including the tree name.

        Returns:
            A local process that waits for its standard input to close.
        """
        launched.append((port, options))
        with request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            assert response.read() == b'{"status": "ok"}'
        return Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=PIPE)

    monkeypatch.setattr(
        paraview_session, "run_paraview_with_plugin_client_server", launch
    )
    session = paraview_session.open_dataset_in_paraview(dataset)
    try:
        assert 8081 <= session.port <= 8090
        assert launched == [(session.port, {"tree_name": "selected"})]
        assert session.server.server_address[0] == "127.0.0.1"
        assert session.server.context.default_dataset_uri == str(dataset.resolve())
        with request.urlopen(
            f"http://127.0.0.1:{session.port}/health", timeout=2
        ) as response:
            assert response.read() == b'{"status": "ok"}'
    finally:
        assert session.process.stdin is not None
        session.process.stdin.close()
        session.process.wait(timeout=5)
        session.close()
        session.close()


def test_launch_failure_releases_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "selected"
    dataset.mkdir()

    def fail(port: int, options: dict[str, str], **_: object) -> None:
        """Raise when ParaView cannot be started.

        Args:
            port: Port of the viewer-owned data API.
            options: ParaView source settings.
        """
        assert options == {"tree_name": "selected"}
        raise OSError(f"Cannot launch on {port}")

    monkeypatch.setattr(
        paraview_session, "run_paraview_with_plugin_client_server", fail
    )
    with pytest.raises(OSError, match="Cannot launch on"):
        paraview_session.open_dataset_in_paraview(dataset)


def test_session_accepts_windows_paraview_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Windows process wrapper satisfies the beartyped session process type."""
    dataset = tmp_path / "selected"
    dataset.mkdir()
    launcher = Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=PIPE)
    assert launcher.stdin is not None
    process = paraview_plugin._WindowsParaViewProcess(launcher, 4242, "123456789")
    monkeypatch.setattr(
        paraview_session,
        "run_paraview_with_plugin_client_server",
        lambda **_: process,
    )

    session = paraview_session.open_dataset_in_paraview(dataset)
    try:
        assert session.process is process
        assert session in paraview_session._sessions
    finally:
        launcher.stdin.close()
        deadline = time.monotonic() + 10
        while session in paraview_session._sessions:
            assert time.monotonic() < deadline, "the session did not close"
            time.sleep(0.05)
        if launcher.poll() is None:
            launcher.kill()
        launcher.wait(timeout=5)


def test_session_construction_failure_stops_process_and_releases_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed session construction stops ParaView and closes the API server."""
    dataset = tmp_path / "selected"
    dataset.mkdir()
    calls: list[object] = []
    port = 0

    class Process:
        uses_process_group = False
        pid = 4242
        returncode = None

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            calls.append("terminate")

        def wait(self, timeout: float | None = None) -> int:
            calls.append(("wait", timeout))
            return 0

        def kill(self) -> None:
            calls.append("kill")

    class FailingSession:
        def __init__(self, server: object, process: object, _thread: object) -> None:
            nonlocal port
            port = server.server_port
            calls.append(("init", process))
            raise RuntimeError("session failed")

    process = Process()
    monkeypatch.setattr(
        paraview_session,
        "run_paraview_with_plugin_client_server",
        lambda **_: process,
    )
    monkeypatch.setattr(paraview_session, "ParaViewSession", FailingSession)
    monkeypatch.setattr(paraview_session, "_PARAVIEW_PORTS", (0,))

    with pytest.raises(RuntimeError, match="session failed"):
        paraview_session.open_dataset_in_paraview(dataset)

    assert ("init", process) in calls
    assert "terminate" in calls
    assert ("wait", 5) in calls
    with socket.socket() as released:
        released.bind(("127.0.0.1", port))


def test_session_failure_logs_process_stop_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed process stop is logged while the API server is still released."""
    dataset = tmp_path / "selected"
    dataset.mkdir()
    port = 0

    class Process:
        uses_process_group = False
        pid = 4242
        returncode = None

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

        def kill(self) -> None:
            pass

    class FailingSession:
        def __init__(self, server: object, _process: object, _thread: object) -> None:
            nonlocal port
            port = server.server_port
            raise RuntimeError("session failed")

    def fail_stop(process: object) -> None:
        assert isinstance(process, Process)
        raise OSError("cannot stop")

    monkeypatch.setattr(
        paraview_session,
        "run_paraview_with_plugin_client_server",
        lambda **_: Process(),
    )
    monkeypatch.setattr(paraview_session, "ParaViewSession", FailingSession)
    monkeypatch.setattr(paraview_session, "_PARAVIEW_PORTS", (0,))
    monkeypatch.setattr(paraview_session, "_stop_process", fail_stop)

    with pytest.raises(RuntimeError, match="session failed"):
        paraview_session.open_dataset_in_paraview(dataset)

    assert "Failed to stop ParaView after session failure" in caplog.text
    with socket.socket() as released:
        released.bind(("127.0.0.1", port))


def test_missing_dataset_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        paraview_session.open_dataset_in_paraview(tmp_path / "missing")

    file = tmp_path / "file"
    file.touch()
    with pytest.raises(FileNotFoundError, match="not a directory"):
        paraview_session.open_dataset_in_paraview(file)


def test_session_closes_after_paraview_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process watcher releases the API even when waiting fails."""
    dataset = tmp_path / "selected"
    dataset.mkdir()

    class Process(Popen[bytes]):
        """Raise a wait error after a real local process exits."""

        def wait(self, timeout: float | None = None) -> int:
            """Wait for the process to exit, then simulate a wait error.

            Args:
                timeout: Maximum number of seconds to wait.

            Returns:
                No value, because the simulated error is always raised.

            Raises:
                OSError: After the local process has exited.
            """
            super().wait(timeout=timeout)
            raise OSError("wait failed")

    process = Process(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=PIPE
    )
    monkeypatch.setattr(
        paraview_session,
        "run_paraview_with_plugin_client_server",
        lambda **_: process,
    )
    session = paraview_session.open_dataset_in_paraview(dataset)
    try:
        assert session in paraview_session._sessions
        assert process.stdin is not None
        process.stdin.close()
        # Both the watcher and shutdown cleanup should be safe to call.
        paraview_session._close_sessions()
        assert session not in paraview_session._sessions
    finally:
        if process.stdin is not None:
            process.stdin.close()
        Popen.wait(process, timeout=5)
        session.close()


def test_session_logs_a_failed_paraview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A ParaView that stops with an error leaves a trace in the viewer log."""
    process = Popen([sys.executable, "-c", "raise SystemExit(3)"])
    process.wait(timeout=30)
    monkeypatch.setattr(
        paraview_session,
        "run_paraview_with_plugin_client_server",
        lambda **_: process,
    )
    session = paraview_session.open_dataset_in_paraview(tmp_path)
    session._wait_for_paraview()
    assert "ParaView exited with code 3" in caplog.text


def test_server_skips_occupied_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the next candidate when a real socket occupies the first port."""
    with socket.socket() as occupied, socket.socket() as available:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        available.bind(("127.0.0.1", 0))
        occupied_port = occupied.getsockname()[1]
        available_port = available.getsockname()[1]
        available.close()
        monkeypatch.setattr(
            paraview_session, "_PARAVIEW_PORTS", (occupied_port, available_port)
        )
        server = paraview_session._create_server(paraview_session.ServeContext())
        try:
            assert server.server_port == available_port
        finally:
            server.server_close()


def test_server_reports_exhausted_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report exhaustion rather than fall back to an OS-assigned port."""
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        monkeypatch.setattr(
            paraview_session, "_PARAVIEW_PORTS", (occupied.getsockname()[1],)
        )
        with pytest.raises(OSError, match="no available port in 8081-8090"):
            paraview_session._create_server(paraview_session.ServeContext())


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EINVAL])
def test_server_handles_bind_errors(
    monkeypatch: pytest.MonkeyPatch, error_number: int
) -> None:
    """Skip denied ports, but propagate unexpected server errors."""
    attempted: list[int] = []

    def fail(address: tuple[str, int], context: object) -> None:
        """Record the bind attempt and simulate an operating system error.

        Args:
            address: Loopback address and candidate API port.
            context: Dataset serving context.
        """
        assert isinstance(context, paraview_session.ServeContext)
        attempted.append(address[1])
        raise OSError(error_number, "bind failed")

    monkeypatch.setattr(paraview_session, "_ServeHTTPServer", fail)
    message = "no available port" if error_number == errno.EACCES else "bind failed"
    with pytest.raises(OSError, match=message):
        paraview_session._create_server(paraview_session.ServeContext())
    expected = list(range(8081, 8091)) if error_number == errno.EACCES else [8081]
    assert attempted == expected


def test_port_is_released_when_paraview_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The API port is free again once the ParaView process has ended."""
    process = Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=PIPE)
    monkeypatch.setattr(
        paraview_session,
        "run_paraview_with_plugin_client_server",
        lambda **_: process,
    )
    # A random port: tests running in parallel cannot take it once released.
    monkeypatch.setattr(paraview_session, "_PARAVIEW_PORTS", (0,))
    session = paraview_session.open_dataset_in_paraview(tmp_path)

    def is_released() -> bool:
        """Return whether another program can bind the API port."""
        with socket.socket() as other:
            try:
                other.bind(("127.0.0.1", session.port))
            except OSError:
                return False
        return True

    assert not is_released()
    process.communicate(timeout=30)
    deadline = time.monotonic() + 10
    while not is_released():
        assert time.monotonic() < deadline, "the port is still in use"
        time.sleep(0.05)
