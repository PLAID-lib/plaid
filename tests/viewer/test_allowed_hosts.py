"""Tests of a running viewer: accepted hosts, locked dataset and lifetime."""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable, Iterator
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trame")

from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from trame_server.client import Client, ConnectionStatus

from plaid.viewer.cache import _process_is_alive, sweep_orphans
from plaid.viewer.config import ViewerConfig
from plaid.viewer.trame_app.server import _host_middleware

WEBSOCKET_HEADERS = {
    "Connection": "Upgrade",
    "Upgrade": "websocket",
    "Sec-WebSocket-Version": "13",
    "Sec-WebSocket-Key": "AAAAAAAAAAAAAAAAAAAAAA==",
}


def _status(port: int, path: str, host: str, origin: str | None = None) -> int:
    """Send a request with the given headers and return its status."""
    headers = {"Host": host}
    if origin is not None:
        headers["Origin"] = origin
    if path == "/ws":
        headers |= WEBSOCKET_HEADERS
    connection = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        connection.request("GET", path, headers=headers)
        return connection.getresponse().status
    finally:
        connection.close()


def _is_free(port: int) -> bool:
    """Return whether no other server, such as another test run, has ``port``."""
    with socket.socket() as candidate:
        try:
            candidate.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


@contextlib.contextmanager
def _running_viewer(
    root: Path, *args: str, trame_args: tuple[str, ...] = ()
) -> Iterator[tuple[int, subprocess.Popen]]:
    """Run ``plaid-viewer`` and yield its port and process.

    Args:
        root: Directory that receives the log and the preferences.
        *args: Options of ``plaid-viewer``.
        trame_args: Options that trame reads itself, to change its defaults.
    """
    worker = int(os.environ.get("PYTEST_XDIST_WORKER", "gw0")[2:]) % 24
    # Not a port chosen by the system: WSL can refuse connections to it.
    ports = range(32100 + 25 * worker, 32125 + 25 * worker)
    port = next(port for port in random.sample(ports, 25) if _is_free(port))
    code = f"from plaid.viewer.cli import main; main({[*args, '--port', str(port)]!r})"
    command = [sys.executable, "-c", code, *trame_args]
    log = root / "log"
    with log.open("w") as output:
        process = subprocess.Popen(
            command,
            env={**os.environ, "PLAID_VIEWER_CONFIG_FILE": str(root / "viewer.json")},
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 120
        while True:
            try:
                _status(port, "/", "localhost")
                break
            except OSError:
                code = process.poll()
                if sys.platform == "win32" and code is not None and code >= 0xC0000000:
                    # GitHub runners have no OpenGL driver, and no EGL to replace it.
                    pytest.skip(f"VTK crashes without OpenGL (exit code {code:#x})")
                if code is not None or time.monotonic() > deadline:
                    # A negative code is a crash: VTK needs EGL without a display.
                    pytest.fail(
                        f"The viewer did not start (exit code {code}): "
                        f"{log.read_text()}"
                    )
                time.sleep(0.2)
        yield port, process
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.fixture(scope="module")
def viewer_port(tmp_path_factory: pytest.TempPathFactory) -> Iterator[int]:
    """Run ``plaid-viewer --allowed-host Viewer.example`` and return its port."""
    root = tmp_path_factory.mktemp("viewer")
    args = ("--datasets-root", str(root), "--allowed-host", "Viewer.example")
    with _running_viewer(root, *args) as (port, _process):
        yield port


# One test per list, not per case: each pytest-xdist worker starts its own viewer.
ACCEPTED = [
    ("localhost:9000", None),
    ("localhost:9000", "http://localhost:9000"),
    ("127.0.0.1:9000", "http://127.0.0.1:9000"),
    ("[::1]:9000", "http://[::1]:9000"),
    ("192.0.2.7", "http://192.0.2.7"),
    ("viewer.example", "https://viewer.example"),
    # A proxy that replaces the host, or drops the port.
    ("127.0.0.1:8080", "https://viewer.example"),
    ("viewer.example", "https://viewer.example:8443"),
]
REFUSED = [
    ("other.example", None),
    ("other.example", "http://other.example"),
    ("other.example", "https://viewer.example"),
    ("localhost:9000", "http://other.example"),
    ("localhost:9000", "http://localhost:3000"),
    ("viewer.example", "https://viewer.example.other.example"),
    ("localhost:9000", "null"),
    ("localhost:9000", "http://["),
    ("", None),
]


def test_expected_hosts_are_accepted(viewer_port: int) -> None:
    """The page and its WebSocket work through every documented address."""
    for path, status in (("/index.html", 200), ("/ws", 101)):
        for host, origin in ACCEPTED:
            assert _status(viewer_port, path, host, origin) == status, (host, origin)


def test_other_hosts_and_origins_are_refused(viewer_port: int) -> None:
    """The rule does not depend on the route."""
    for path in ("/ws", "/", "/index.html", "/unknown"):
        for host, origin in REFUSED:
            assert _status(viewer_port, path, host, origin) == 403, (path, host, origin)


@pytest.mark.parametrize(("host", "status"), [("node2:8080", 200), ("node3", 403)])
def test_bind_host_is_accepted(host: str, status: int) -> None:
    """The name given as bind address is an expected host."""

    async def _handler(_request: web.Request) -> web.Response:
        return web.Response()

    request = make_mocked_request("GET", "/", headers={"Host": host})
    middleware = _host_middleware(ViewerConfig(host="Node2"))
    assert asyncio.run(middleware(request, _handler)).status == status


def test_viewer_stays_up_without_a_browser(tmp_path: Path) -> None:
    """The delay after which trame stops an unused server does not apply."""
    args = ("--datasets-root", str(tmp_path))
    with _running_viewer(tmp_path, *args, trame_args=("--timeout", "1")) as (
        _port,
        process,
    ):
        with pytest.raises(subprocess.TimeoutExpired):
            process.wait(timeout=5)


DATASET = Path(__file__).resolve().parents[1] / "containers" / "dataset_cgns"


class _RemoteViewer:
    """A client of a running viewer, connected through its WebSocket."""

    def __init__(self, client: Client) -> None:
        self._client = client

    async def state(self) -> dict[str, Any]:
        """Return the state held by the server."""
        reply = await self._client._session.call("trame.state.get")
        return (await reply)["state"]

    async def write(self, **values: object) -> None:
        """Send new values of the state to the server."""
        delta = [{"key": key, "value": value} for key, value in values.items()]
        await (await self._client._session.call("trame.state.update", [delta]))

    async def click(self, tag: str, *args: object) -> None:
        """Call the handler of the first control whose tag matches ``tag``."""
        template = (await self.state())["trame__template_main"]
        control = re.search(rf"<[^>]*{tag}[^>]*trigger\('(\w+)'", template)
        assert control is not None, tag
        await self._client.call_trigger(control[1], list(args))


@contextlib.asynccontextmanager
async def _connect(port: int) -> AsyncIterator[_RemoteViewer]:
    """Connect to the viewer that listens on ``port``."""
    client = Client(f"ws://127.0.0.1:{port}/ws")
    connection = asyncio.create_task(client.connect(secret="wslink-secret"))
    try:
        while client.connected != ConnectionStatus.CONNECTED:
            if connection.done():
                connection.result()
            await asyncio.sleep(0.05)
        yield _RemoteViewer(client)
    finally:
        await client.disconnect()
        await asyncio.gather(connection, return_exceptions=True)


def test_locked_dataset_is_the_only_one_served(tmp_path: Path) -> None:
    """With ``--disable-dataset-change`` alone, the datasets root is fixed too."""
    root, other = tmp_path / "root", tmp_path / "other"
    for copy in (root / "ds", root / "sibling", other / "ds", other / "elsewhere"):
        shutil.copytree(DATASET, copy)
    for name in ("ds", "elsewhere"):  # To tell the two ``ds`` apart.
        shutil.rmtree(other / name / "data" / "test")

    async def scenario(port: int) -> None:
        async with _connect(port) as viewer:

            async def check_unchanged(action: object) -> None:
                state = await viewer.state()
                assert state["dataset_id"] == "ds", action
                assert sorted(state["splits"]) == ["test", "train"], action
                assert state["local_dataset_ids"] == ["ds", "sibling"], action
                assert (state["hub_repos"], state["browse_entries"]) == ([], []), action

            for tag, *args in (
                ('label="Datasets root"',),
                ('icon="mdi-folder-open"',),
                ('label="Hugging Face Hub dataset"',),
                ("in hub_repos", "org/repo"),
                ("in browse_entries", str(other)),
                ('v-if="browse_parent"',),
                ('VBtn color="primary" variant',),  # "Select" in the browser.
            ):
                await viewer.write(
                    allow_root_change=True,
                    allow_dataset_change=True,
                    datasets_root_text=str(other),
                    browse_cwd=str(other),
                    browse_parent=str(other),
                    hub_repo_input="org/repo",
                )
                await viewer.click(tag, *args)
                await check_unchanged(tag)
            for dataset_id in ("sibling", "elsewhere", str(other / "elsewhere")):
                await viewer.write(dataset_id=dataset_id)
                await check_unchanged(dataset_id)

    args = ("--datasets-root", str(root), "--browse-roots", str(tmp_path))
    args += ("--dataset-id", "ds", "--disable-dataset-change")
    with _running_viewer(tmp_path, *args) as (port, _process):
        asyncio.run(asyncio.wait_for(scenario(port), 60))


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX signals and a script")
@pytest.mark.parametrize(
    "command", ["exec sleep 300", "sleep 300 & echo $! > PID; wait"]
)
@pytest.mark.parametrize("name", ["SIGTERM", "SIGKILL"])
def test_paraview_and_temporary_files_do_not_outlive_the_viewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, command: str
) -> None:
    """A killed viewer cannot stop ParaView: its files are removed later."""
    temporary, pid_file = tmp_path / "tmp", tmp_path / "pid"
    temporary.mkdir()
    paraview = tmp_path / "paraview"
    # ParaView itself, or a script that starts it.
    script = f"echo $$ > PID; {command}" if "exec" in command else command
    paraview.write_text(f"#!/bin/sh\n{script}\n".replace("PID", str(pid_file)))
    paraview.chmod(0o755)
    monkeypatch.setenv("PARAVIEW_EXEC", str(paraview))
    monkeypatch.setenv("TMPDIR", str(temporary))
    shutil.copytree(DATASET, tmp_path / "root" / "ds")

    async def scenario(port: int) -> None:
        async with _connect(port) as viewer:
            await viewer.click("source_tab !== 'local'")
            status = (await viewer.state())["paraview_status"]
            assert status.startswith("Opened ds in ParaView")

    def wait_until(condition: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 30
        while not condition():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    args = ("--datasets-root", str(tmp_path / "root"))
    with _running_viewer(tmp_path, *args) as (port, process):
        asyncio.run(asyncio.wait_for(scenario(port), 60))
        wait_until(lambda: pid_file.exists() and pid_file.read_text() != "")
        pid = int(pid_file.read_text())
        assert len(list(temporary.iterdir())) == 2
        process.send_signal(getattr(signal, name))
        process.wait(timeout=30)
        try:
            if name == "SIGTERM":
                wait_until(lambda: not _process_is_alive(pid))
            else:
                sweep_orphans(temporary)
            assert list(temporary.iterdir()) == []
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
