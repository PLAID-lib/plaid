"""Tests of the hosts and origins that a running viewer accepts."""

from __future__ import annotations

import asyncio
import os
import random
import subprocess
import sys
import time
from collections.abc import Iterator
from http.client import HTTPConnection

import pytest

pytest.importorskip("trame")

from aiohttp import web
from aiohttp.test_utils import make_mocked_request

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


@pytest.fixture(scope="module")
def viewer_port(tmp_path_factory: pytest.TempPathFactory) -> Iterator[int]:
    """Run ``plaid-viewer --allowed-host Viewer.example`` and return its port."""
    root = tmp_path_factory.mktemp("viewer")
    worker = int(os.environ.get("PYTEST_XDIST_WORKER", "gw0")[2:]) % 24
    # Not a port chosen by the system: WSL can refuse connections to it.
    port = 32100 + 25 * worker + random.randrange(25)
    command = [sys.executable, "-m", "plaid.viewer.cli", "--port", str(port)]
    command += ["--datasets-root", str(root), "--allowed-host", "Viewer.example"]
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
        yield port
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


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
