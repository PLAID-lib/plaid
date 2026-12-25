"""Tests for the PLAID HTTP server entry points."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from http.client import HTTPConnection, HTTPResponse
from http.server import HTTPServer, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from plaid.cli import serve
from plaid.cli.serve import ServeContext, _ServeHTTPServer
from plaid.containers import Sample
from plaid.problem_definition import ProblemDefinition
from plaid.storage import save_to_disk
from plaid.utils.process_client import PlaidClient
from plaid.utils.sample_json import sample_from_json_payload

DATASETS = Path(__file__).parents[1] / "containers"


@pytest.fixture(autouse=True)
def restore_signals() -> Generator[None, None, None]:
    """Restore the signal handlers replaced by ``serve.main``."""
    names = [name for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)]
    handlers = {name: signal.getsignal(getattr(signal, name)) for name in names}
    yield
    for name, handler in handlers.items():
        signal.signal(getattr(signal, name), handler)


@pytest.fixture()
def serve_url(tmp_path, loopback) -> Generator[str, None, None]:
    """Run a local PLAID server and yield its host/port endpoint.

    Yields:
        URL base for the temporary HTTP server.
    """
    server = _ServeHTTPServer((loopback, 0), ServeContext(dataset_root=str(tmp_path)))
    server_address = server.server_address
    host = str(server_address[0])
    port = int(server_address[1])
    server_thread = threading.Thread(
        target=server.serve_forever, args=(0.01,), daemon=True
    )
    server_thread.start()

    try:
        yield f"{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)


@pytest.fixture()
def sample_serve_url(
    monkeypatch,
    loopback,
) -> Generator[tuple[str, list[dict[str, object]]], None, None]:
    """Run a local PLAID server with fake sample serialization.

    Yields:
        Tuple containing URL base and calls captured by the fake context.
    """
    calls: list[dict[str, object]] = []

    class FakeContext(ServeContext):
        def resolve_dataset_uri(self, payload):
            calls.append({"method": "resolve_dataset_uri", "payload": payload})
            return str(payload["dataset"])

        def get_sample_objects(self, dataset_uri, split, sample_ids):
            calls.append(
                {
                    "method": "get_sample_objects",
                    "dataset_uri": dataset_uri,
                    "split": split,
                    "sample_ids": sample_ids,
                }
            )
            return [f"sample-{sample_id}" for sample_id in sample_ids]

    monkeypatch.setattr(
        serve,
        "sample_to_json_payload",
        lambda sample: {"serialized": sample},
    )
    server = _ServeHTTPServer((loopback, 0), FakeContext())
    server_address = server.server_address
    host = str(server_address[0])
    port = int(server_address[1])
    server_thread = threading.Thread(
        target=server.serve_forever, args=(0.01,), daemon=True
    )
    server_thread.start()

    try:
        yield f"{host}:{port}", calls
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)


def _get_json(url_base: str, path: str) -> tuple[int, dict[str, object]]:
    """Perform a GET request and decode the JSON payload.

    Args:
        url_base: Host/port string.
        path: HTTP path.

    Returns:
        Tuple of status code and JSON-decoded object.
    """
    connection = HTTPConnection(url_base)
    connection.request("GET", path)
    response = connection.getresponse()
    payload = json.loads(response.read().decode("utf-8"))
    connection.close()
    return response.status, payload


def _post_json(
    url_base: str,
    path: str,
    payload: dict[str, object] | None = None,
) -> tuple[int, dict[str, object]]:
    """Perform a POST request and decode the JSON payload.

    Args:
        url_base: Host/port string.
        path: HTTP path.
        payload: JSON payload sent in the request body.

    Returns:
        Tuple of status code and JSON-decoded object.
    """
    body = json.dumps(payload or {}).encode("utf-8")
    connection = HTTPConnection(url_base)
    connection.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    response_payload = json.loads(response.read().decode("utf-8"))
    connection.close()
    return response.status, response_payload


def _post_raw(
    url_base: str,
    path: str,
    body: bytes,
) -> tuple[int, dict[str, object]]:
    connection = HTTPConnection(url_base)
    connection.request(
        "POST",
        path,
        body=body,
        headers={"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    response_payload = json.loads(response.read().decode("utf-8"))
    connection.close()
    return response.status, response_payload


def _post_without_network(
    context: ServeContext,
    path: str,
    payload: dict[str, object] | bytes,
    content_length: int | None = None,
) -> tuple[int, dict[str, object]]:
    """Run the request handler over a socket pair, without a TCP connection.

    Args:
        context: Serving context.
        path: HTTP path.
        payload: JSON payload or raw request body.
        content_length: Declared body size, when it differs from the real one.

    Returns:
        Tuple of status code and JSON-decoded object.
    """
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    length = len(body) if content_length is None else content_length
    client, server_side = socket.socketpair()
    with client, server_side:
        client.settimeout(10)
        request = (
            f"POST {path} HTTP/1.0\r\nHost: localhost\r\n"
            f"Content-Length: {length}\r\n\r\n".encode()
            + body
        )
        # Large bodies do not fit in the socket buffer of macOS.
        sender = threading.Thread(target=client.sendall, args=(request,), daemon=True)
        sender.start()
        # Response bodies must fit in the socket buffer: nothing reads it meanwhile.
        server = SimpleNamespace(context=context, allowed_hosts={"localhost"})
        serve._Handler(server_side, ("test", 0), server)
        sender.join()
        response = HTTPResponse(client)
        response.begin()
        return response.status, json.loads(response.read())


def _reply_to(request: bytes, server=None) -> tuple[int, dict[str, object]]:
    """Send a raw request over a socket pair, and return the reply of the server.

    As HTTP clients, this reads the reply once the request is sent, then disconnects.
    There is no TCP connection: with some network modes, WSL sends those of 127.0.0.1
    through Windows, which resets some of them.
    """
    if server is None:
        server = SimpleNamespace(
            context=ServeContext(default_dataset_uri="data"),
            allowed_hosts={"localhost"},
        )
    client, server_side = socket.socketpair()

    def handle():
        with server_side:
            serve._Handler(server_side, ("test", 0), server)

    handler = threading.Thread(target=handle, daemon=True)
    with client:
        client.settimeout(10)
        handler.start()
        client.sendall(request)
        response = HTTPResponse(client)
        response.begin()
        reply = response.status, json.loads(response.read())
        response.close()
    handler.join(timeout=10)
    assert not handler.is_alive()
    return reply


def test_health_entry_point_returns_ok(serve_url: str) -> None:
    """Health route should return status OK."""
    status, payload = _get_json(serve_url, "/health")

    assert status == 200
    assert payload == {"status": "ok"}


def test_entry_points_route_returns_available_endpoints(serve_url: str) -> None:
    """Entry points route should expose supported server capabilities."""
    status, payload = _get_json(serve_url, "/entry_points")

    assert status == 200
    assert payload == {
        "process": False,
        "problem_definition": True,
        "infos": True,
        "samples": True,
    }


def test_unknown_route_returns_not_found(serve_url: str) -> None:
    """Unknown routes should return a 404 payload."""
    status, payload = _get_json(serve_url, "/unknown")

    assert status == 404
    assert payload == {"GET error": "Not Found"}


def test_post_health_entry_point_returns_ok(serve_url: str) -> None:
    """POST health route should match the Plaid serve interface."""
    status, payload = _post_json(serve_url, "/health")

    assert status == 200
    assert payload == {"status": "ok"}


def test_post_process_returns_not_implemented(serve_url: str) -> None:
    """POST process route should be explicit but unsupported by PLAID serve."""
    status, payload = _post_json(serve_url, "/process")

    assert status == 501
    assert payload == {"error": "Endpoint /process is not supported by PLAID serve"}


def test_post_unknown_route_returns_not_found(serve_url: str) -> None:
    """Unknown POST routes should return a 404 payload."""
    status, payload = _post_json(serve_url, "/unknown")

    assert status == 404
    assert payload == {"POST error": "Not Found"}


def test_post_infos_returns_dataset_infos(
    monkeypatch, tmp_path, serve_url: str
) -> None:
    """POST infos route should load dataset infos from the provided dataset."""
    monkeypatch.setattr(
        ServeContext,
        "get_infos",
        staticmethod(lambda dataset_uri: {"dataset_uri": dataset_uri}),
    )

    status, payload = _post_json(serve_url, "/infos", {"dataset": "dataset"})

    assert status == 200
    assert payload == {"dataset_uri": str(tmp_path.resolve() / "dataset")}


def test_post_problem_definition_returns_selected_definition(
    monkeypatch,
    tmp_path,
    serve_url: str,
) -> None:
    """POST problem_definition route should load the requested definition."""
    calls = []

    def fake_get_problem_definition(dataset_uri, name=None):
        calls.append({"dataset_uri": dataset_uri, "name": name})
        return {
            "name": name,
            "input_features": [],
            "output_features": [],
        }

    monkeypatch.setattr(
        ServeContext,
        "get_problem_definition",
        staticmethod(fake_get_problem_definition),
    )

    status, payload = _post_json(
        serve_url,
        "/problem_definition",
        {"dataset": "dataset", "problem_definition": "regression_8"},
    )

    assert status == 200
    assert payload["name"] == "regression_8"
    assert isinstance(payload["input_features"], list)
    assert isinstance(payload["output_features"], list)
    dataset_uri = str(tmp_path.resolve() / "dataset")
    assert calls == [{"dataset_uri": dataset_uri, "name": "regression_8"}]


def test_post_samples_rejects_missing_sample_ids(serve_url: str) -> None:
    """Sample route should validate request payload fields."""
    status, payload = _post_json(
        serve_url,
        "/samples",
        {"dataset": "datamain/PhysArena_Tensile2d"},
    )

    assert status == 400
    assert "sample_ids" in str(payload["error"])


def test_post_dataset_route_rejects_invalid_json_body(serve_url: str) -> None:
    """Dataset routes should reject invalid JSON request bodies."""
    status, payload = _post_raw(serve_url, "/infos", b"[")

    assert status == 400
    assert "Expecting value" in str(payload["error"])


def test_post_problem_definition_rejects_non_string_name(serve_url: str) -> None:
    """Problem definition selector must be a string when provided."""
    status, payload = _post_json(
        serve_url,
        "/problem_definition",
        {"dataset": "datamain/PhysArena_Tensile2d", "problem_definition": 1},
    )

    assert status == 400
    assert payload == {"error": "problem_definition must be a string"}


def test_post_samples_returns_serialized_samples(sample_serve_url) -> None:
    """Sample route should resolve samples and serialize them to JSON payloads."""
    url_base, calls = sample_serve_url

    status, payload = _post_json(
        url_base,
        "/samples",
        {"dataset": "memory://dataset", "split": " train ", "sample_ids": [0, 2]},
    )

    assert status == 200
    assert payload == {
        "samples": [{"serialized": "sample-0"}, {"serialized": "sample-2"}]
    }
    assert calls == [
        {
            "method": "resolve_dataset_uri",
            "payload": {
                "dataset": "memory://dataset",
                "split": " train ",
                "sample_ids": [0, 2],
            },
        },
        {
            "method": "get_sample_objects",
            "dataset_uri": "memory://dataset",
            "split": "train",
            "sample_ids": [0, 2],
        },
    ]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"dataset": " /tmp/data "}, "/tmp/data"),
        ({"uri": "s3://bucket"}, "s3://bucket"),
    ],
)
def test_parse_dataset_uri_accepts_dataset_or_uri(payload, expected):
    """Dataset URI parsing should accept both supported field names."""
    assert serve._parse_dataset_uri(payload) == expected


def test_resolve_dataset_uri_uses_default_when_request_has_no_dataset(tmp_path):
    """The serve context should fall back to its configured default dataset."""
    context = ServeContext(default_dataset_uri=f"{tmp_path} ")

    assert context.resolve_dataset_uri({}) == str(tmp_path.resolve())


def test_resolve_dataset_uri_requires_dataset_without_default():
    """A request needs a dataset URI when the server has no default dataset."""
    with pytest.raises(ValueError, match="dataset path/URI is required"):
        ServeContext().resolve_dataset_uri({})


@pytest.fixture()
def dataset_tree(tmp_path):
    """Create a root with one dataset, a dataset outside it, and links to both."""
    root = tmp_path / "root"
    (root / "dataset").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    (tmp_path / "root-sibling").mkdir()
    (root / "inner_link").symlink_to(root / "dataset")
    (root / "outer_link").symlink_to(tmp_path / "outside")
    (root / "loop").symlink_to(root / "loop")
    return tmp_path.resolve()


@pytest.mark.parametrize(
    "requested",
    ["dataset", "./dataset/", "dataset/../dataset", "inner_link", "{tmp}/root/dataset"],
)
@pytest.mark.parametrize("mode", ["dataset", "root"])
def test_authorized_dataset_has_one_resolved_path(
    dataset_tree, monkeypatch, requested, mode
):
    """Every spelling of an authorized dataset gives the same cache key."""
    root = dataset_tree / "root"
    monkeypatch.chdir(root if mode == "dataset" else dataset_tree)
    context = (
        ServeContext(default_dataset_uri=str(root / "inner_link"))
        if mode == "dataset"
        else ServeContext(dataset_root=str(root))
    )

    resolved = context.resolve_dataset_uri(
        {"dataset": requested.format(tmp=dataset_tree)}
    )

    assert resolved == str(root / "dataset")


@pytest.mark.parametrize("route", ["/infos", "/samples"])
@pytest.mark.parametrize(
    "requested",
    [
        "../outside",
        "../missing",
        "../root-sibling",
        "outer_link",
        "missing",
        "dataset",
        "loop",
        "nul\0byte",
        "x" * 5000,
        "{tmp}/outside",
        "/etc",
        "/missing",
    ],
)
@pytest.mark.parametrize("mode", ["dataset", "root", "none"])
def test_unavailable_datasets_give_the_same_error(
    dataset_tree, monkeypatch, requested, route, mode
):
    """Refused, missing and invalid datasets cannot be told apart."""
    root = dataset_tree / "root"
    monkeypatch.chdir(root)
    context = {
        "dataset": ServeContext(default_dataset_uri=str(root / "dataset")),
        "root": ServeContext(dataset_root=str(root)),
        "none": ServeContext(),
    }[mode]

    status, payload = _post_without_network(
        context,
        route,
        {"dataset": requested.format(tmp=dataset_tree), "sample_ids": [0]},
    )

    assert (status, payload) == (400, {"error": "Dataset is not available"})
    assert context.stores == {}


@pytest.mark.parametrize("route", ["/infos", "/samples"])
def test_root_serves_only_the_datasets_it_contains(tmp_path, loopback, route):
    """The same readable dataset is served inside the root, and refused outside it."""
    root = tmp_path / "root"
    for parent in (root, tmp_path / "outside", tmp_path / "root-sibling"):
        shutil.copytree(DATASETS / "dataset_cgns", parent / "dataset")
    (root / "outer_link").symlink_to(tmp_path / "outside")

    def post(port, requested):
        payload = {"dataset": str(requested), "split": "train", "sample_ids": [0]}
        return _post_json(f"{loopback}:{port}", route, payload)

    context = ServeContext(dataset_root=str(root))
    with _running(_ServeHTTPServer((loopback, 0), context)) as port:
        for requested in ("dataset", root / "dataset"):
            assert post(port, requested)[0] == 200, requested
        for requested in (
            "../outside/dataset",
            tmp_path / "outside" / "dataset",
            "outer_link/dataset",
            "../root-sibling/dataset",
            tmp_path / "root-sibling" / "dataset",
        ):
            assert post(port, requested) == (
                400,
                {"error": "Dataset is not available"},
            ), requested


@pytest.mark.parametrize("name", ["dataset_cgns", "dataset_hf"])
def test_post_samples_rejects_out_of_range_ids(name):
    """Unknown sample IDs are client errors for every storage backend."""
    context = ServeContext(dataset_root=str(DATASETS))
    store = context._get_store(str(DATASETS / name))
    split = next(iter(store.datasetdict))

    assert len(context.get_sample_objects(str(DATASETS / name), split, [0])) == 1
    status, payload = _post_without_network(
        context,
        "/samples",
        {"dataset": name, "split": split, "sample_ids": [0, 10**30]},
    )

    assert status == 400
    assert payload == {"error": f"Unknown sample_ids for split {split!r}: [{10**30}]"}


@pytest.mark.parametrize("name", [None, "missing"])
def test_post_problem_definition_rejects_dataset_without_definition(tmp_path, name):
    """A dataset without problem definitions is a client error."""
    status, payload = _post_without_network(
        ServeContext(default_dataset_uri=str(tmp_path)),
        "/problem_definition",
        {"problem_definition": name},
    )

    assert (status, payload) == (400, {"error": "Dataset has no problem definition"})


@pytest.mark.parametrize(
    ("body", "content_length", "message"),
    [
        (b"", serve.MAX_REQUEST_BYTES + 1, "must not exceed"),
        (b"[" * 200_000, None, "nested too deeply"),
        (b"[]", None, "must be a JSON object"),
        (b"\xff", None, "utf-8"),
    ],
)
def test_post_rejects_unusable_bodies(
    monkeypatch, tmp_path, body, content_length, message
):
    """Oversized and malformed bodies are client errors."""
    # A body that is wrongly read never comes: fail quickly instead of waiting.
    monkeypatch.setattr(serve._Handler, "timeout", 2)
    status, payload = _post_without_network(
        ServeContext(default_dataset_uri=str(tmp_path)),
        "/infos",
        body,
        content_length,
    )

    assert status == 400
    assert message in payload["error"]


@pytest.mark.parametrize(
    "sent",
    [
        b"",
        b"POST /infos HTTP/1.1\r\nHost: localhost\r\n",
        b"POST /infos HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{",
    ],
    ids=["nothing", "headers", "body"],
)
def test_stalled_requests_are_closed(monkeypatch, sent):
    """A client that stops sending its request does not keep a thread."""
    assert serve._Handler.timeout == 30
    monkeypatch.setattr(serve._Handler, "timeout", 0.3)
    client, server_side = socket.socketpair()
    with client, server_side:
        client.sendall(sent)
        server = SimpleNamespace(context=ServeContext(), allowed_hosts={"localhost"})
        handler = threading.Thread(
            target=serve._Handler, args=(server_side, ("test", 0), server), daemon=True
        )
        handler.start()
        handler.join(timeout=10)
        assert not handler.is_alive()


@pytest.mark.parametrize("reads", [True, False])
def test_only_clients_that_stop_reading_are_cut(monkeypatch, reads):
    """A slow client gets its whole reply, even if it takes longer than the limit."""
    monkeypatch.setattr(serve._Handler, "timeout", 1)
    infos = {"text": "x" * 6_000_000}
    monkeypatch.setattr(ServeContext, "get_infos", staticmethod(lambda _uri: infos))
    monkeypatch.setattr(ServeContext, "resolve_dataset_uri", lambda *_args: "data")
    client, server_side = socket.socketpair()
    with client, server_side:
        client.settimeout(10)
        if sys.platform == "darwin":
            # The default buffers of 8 KiB make the client too slow for the limit.
            server_side.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 200_000)
            client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 200_000)
        client.sendall(b"POST /infos HTTP/1.0\r\nHost: localhost\r\n\r\n")
        server = SimpleNamespace(context=ServeContext(), allowed_hosts={"localhost"})
        handler = threading.Thread(
            target=serve._Handler, args=(server_side, ("test", 0), server), daemon=True
        )
        start = time.monotonic()
        handler.start()
        received = b""
        while reads and len(received) < 6_000_000:
            received += client.recv(200_000)
            time.sleep(0.05)
        handler.join(timeout=10)
        assert not handler.is_alive()
        assert time.monotonic() - start > 1
        if reads:
            while len(received.partition(b"\r\n\r\n")[2]) < len(json.dumps(infos)):
                received += client.recv(200_000)
            assert json.loads(received.partition(b"\r\n\r\n")[2]) == infos


def test_internal_errors_do_not_expose_details(monkeypatch, tmp_path):
    """Unexpected errors are logged, not returned to the client."""

    def fail(*_args):
        raise OSError("/private/path")

    monkeypatch.setattr(ServeContext, "get_infos", staticmethod(fail))
    status, payload = _post_without_network(
        ServeContext(default_dataset_uri=str(tmp_path)), "/infos", {}
    )

    assert (status, payload) == (500, {"error": "Internal server error"})


@pytest.mark.parametrize(
    ("payload", "expected"),
    [({}, None), ({"split": " train "}, "train")],
)
def test_parse_split_accepts_optional_non_empty_string(payload, expected):
    """Split parsing should strip valid split names and allow omission."""
    assert serve._parse_split(payload) == expected


@pytest.mark.parametrize("split", ["", 1])
def test_parse_split_rejects_invalid_split_values(split):
    """Split parsing should reject non-string and empty split values."""
    with pytest.raises(ValueError, match="split must be a non-empty string"):
        serve._parse_split({"split": split})


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"sample_ids": []},
        {"sample_ids": [1, "2"]},
        {"sample_ids": [-1]},
        {"sample_ids": [0, 1, 0]},
        {"sample_ids": list(range(serve.MAX_SAMPLE_IDS + 1))},
    ],
)
def test_validate_sample_request_rejects_invalid_sample_ids(payload):
    """Sample requests require a non-empty list of non-negative integers."""
    with pytest.raises(ValueError):
        serve._validate_sample_request(payload)


def test_validate_sample_request_returns_sample_ids():
    """Valid sample IDs should be returned unchanged."""
    assert serve._validate_sample_request({"sample_ids": [0, 2]}) == [0, 2]


@pytest.mark.parametrize(
    ("sample_ids", "message"),
    [
        (list(range(serve.MAX_SAMPLE_IDS + 1)), "at most"),
        ([0, 1, 0], "must not contain duplicates"),
    ],
)
def test_post_samples_refuses_list_before_loading(tmp_path, sample_ids, message):
    """Too many or repeated sample IDs are client errors, and load nothing."""
    context = ServeContext(default_dataset_uri=str(tmp_path))

    status, payload = _post_without_network(
        context, "/samples", {"sample_ids": sample_ids}
    )

    assert status == 400
    assert message in payload["error"]
    assert context.stores == {}


@contextmanager
def _running(server: _ServeHTTPServer) -> Generator[int, None, None]:
    """Run a server in a thread and yield its port."""
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_client_reads_more_samples_than_one_request(monkeypatch, loopback, host):
    """The Python client splits large requests, and keeps the order and duplicates."""

    def to_plaid(_dataset, sample_id):
        sample = Sample()
        sample.add_global("id", sample_id)
        return sample

    monkeypatch.setenv("no_proxy", "*")
    context = ServeContext(default_dataset_uri="data")
    store = serve._DatasetStore(
        datasetdict={"train": range(serve.MAX_SAMPLE_IDS + 5)},
        converterdict={"train": SimpleNamespace(to_plaid=to_plaid)},
    )
    context.stores[context.resolve_dataset_uri({})] = store
    sample_ids = [3, *reversed(range(serve.MAX_SAMPLE_IDS + 5)), 3]

    with _running(_ServeHTTPServer((loopback, 0), context)) as port:
        client = PlaidClient(host, port)
        assert client.check_connection()
        samples = client.samples(sample_ids, "train")

    assert [int(sample.get_global("id")) for sample in samples] == sample_ids


def _request_with_hosts(
    method: str,
    path: str,
    hosts: list[str],
    bind_host: str = "127.0.0.1",
    origin: str | None = None,
) -> int:
    """Send a request with the given ``Host`` headers and return its status."""
    server = _ServeHTTPServer(
        (bind_host, 0), ServeContext(), allowed_hosts=["Node1.lan"]
    )
    server.server_close()  # only its settings are used
    headers = [f"Host: {host}" for host in hosts]
    if origin is not None:
        headers.append(f"Origin: {origin}")
    body = "{}" if method == "POST" else ""
    lines = [f"{method} {path} HTTP/1.1", *headers, f"Content-Length: {len(body)}"]
    return _reply_to("\r\n".join([*lines, "", body]).encode(), server)[0]


@pytest.mark.parametrize("port", ["", ":8000"])
@pytest.mark.parametrize(
    "host",
    ["localhost", "LOCALHOST", "127.0.0.1", "[::1]", "192.0.2.7", "node1.lan"],
)
def test_expected_hosts_are_accepted(host, port):
    """IP addresses, localhost and declared names work with or without a port."""
    assert _request_with_hosts("GET", "/health", [host + port]) == 200


@pytest.mark.parametrize("port", ["", ":8000"])
def test_bind_host_is_accepted(monkeypatch, port):
    """The name given as bind address is an expected host."""
    monkeypatch.setattr(ThreadingHTTPServer, "server_bind", _bind_to_loopback)

    assert (
        _request_with_hosts("GET", "/health", ["node2" + port], bind_host="Node2")
        == 200
    )


def _bind_to_loopback(server: ThreadingHTTPServer) -> None:
    """Bind to loopback, whatever the name: test names have no address."""
    server.server_address = ("127.0.0.1", server.server_address[1])
    HTTPServer.server_bind(server)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/health"),
        ("GET", "/entry_points"),
        ("GET", "/unknown"),
        ("POST", "/health"),
        ("POST", "/process"),
        ("POST", "/infos"),
        ("POST", "/problem_definition"),
        ("POST", "/samples"),
        ("OPTIONS", "/samples"),
    ],
)
def test_other_names_are_refused_on_every_route(method, path):
    """The host rule does not depend on the route or the method."""
    assert _request_with_hosts(method, path, ["other.example:8000"]) == 403


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("http://localhost:8000", 200),
        ("http://other.example", 403),
        ("http://localhost:9000", 403),
        ("http://localhost", 403),
        ("http://evil-localhost:8000", 403),
        ("http://localhost:8000.other.example", 403),
        ("null", 403),
    ],
)
def test_requests_of_other_origins_are_refused(origin, status):
    """A page can only send requests to the server it comes from."""
    hosts = ["localhost:8000"]
    assert _request_with_hosts("POST", "/health", hosts, origin=origin) == status


@pytest.mark.parametrize(
    "hosts",
    [
        [],
        [""],
        [":8000"],
        ["localhost", "localhost"],
        ["localhost.other.example"],
        ["127.0.0.1.other.example"],
        ["user@localhost"],
        ["localhost/path"],
        ["localhost:port"],
        ["localhost:8000:8000"],
        ["[::1"],
        ["::1"],
    ],
)
def test_missing_and_malformed_hosts_are_refused(hosts):
    """A request needs exactly one well-formed host."""
    assert _request_with_hosts("GET", "/health", hosts) == 403


@pytest.mark.parametrize(("host", "status"), [("localhost", 400), ("a.example", 403)])
def test_reply_to_a_large_request_is_received(host, status):
    """The client reads the reply after sending the whole body."""
    body = b"x" * (2 * serve.MAX_REQUEST_BYTES)
    head = (
        f"POST /infos HTTP/1.1\r\nHost: {host}\r\nContent-Length: {len(body)}\r\n\r\n"
    )
    received, payload = _reply_to(head.encode() + body)
    assert received == status
    assert "error" in payload


def test_malformed_request_line_is_refused(loopback):
    server = _ServeHTTPServer((loopback, 0), ServeContext())
    with (
        _running(server) as port,
        socket.create_connection((loopback, port), timeout=10) as connection,
    ):
        connection.sendall(b"GET /health HTTP/x\r\nHost: localhost\r\n\r\n")
        with connection.makefile("rb") as reply:
            assert b"400" in reply.read()


def test_serve_context_get_store_loads_and_caches_dataset(monkeypatch, tmp_path):
    """Dataset stores should be loaded once and reused by URI."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    calls = []
    sample = Sample()

    def fake_init_from_disk(path):
        calls.append(path)
        return {"train": ["raw"]}, {
            "train": SimpleNamespace(to_plaid=lambda _data, _i: sample)
        }

    monkeypatch.setattr(serve, "init_from_disk", fake_init_from_disk)
    context = ServeContext()

    first = context._get_store(str(dataset))
    second = context._get_store(str(dataset))

    assert first is second
    assert calls == [str(dataset)]
    assert context.get_sample_objects(str(dataset), "train", [0]) == [sample]


def test_serve_context_get_store_rejects_missing_dataset(tmp_path, caplog):
    """The client gets a neutral message, and the server log says what happened."""
    with pytest.raises(ValueError, match="not available"):
        ServeContext()._get_store(str(tmp_path / "missing"))
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert record.message == f"Failed to load dataset from {tmp_path / 'missing'}"
    assert "it is not a directory" in caplog.text


def test_serve_context_get_store_rejects_empty_dataset(monkeypatch, tmp_path):
    """Datasets without splits should be rejected."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    monkeypatch.setattr(serve, "init_from_disk", lambda _path: ({}, {}))

    with pytest.raises(ValueError, match="no splits"):
        ServeContext()._get_store(str(dataset))


def test_resolve_split_selects_only_split():
    """A single available split can be inferred."""
    store = serve._DatasetStore(datasetdict={"train": []}, converterdict={})

    assert ServeContext._resolve_split(store, None) == "train"


def test_resolve_split_rejects_unknown_or_ambiguous_split():
    """Unknown and ambiguous split requests should produce clear errors."""
    store = serve._DatasetStore(datasetdict={"train": [], "test": []}, converterdict={})

    with pytest.raises(ValueError, match="Unknown split"):
        ServeContext._resolve_split(store, "OOD")
    with pytest.raises(ValueError, match="split is required"):
        ServeContext._resolve_split(store, None)


def test_get_infos_serializes_loaded_infos(monkeypatch):
    """Dataset infos should be returned through model_dump."""
    monkeypatch.setattr(
        serve,
        "load_infos_from_disk",
        lambda dataset_uri: SimpleNamespace(model_dump=lambda: {"uri": dataset_uri}),
    )

    assert ServeContext.get_infos("dataset") == {"uri": "dataset"}


def test_get_problem_definition_selects_requested_definition(monkeypatch):
    """Requested problem definitions should be selected by name."""
    monkeypatch.setattr(
        serve,
        "load_problem_definitions_from_disk",
        lambda _dataset_uri: {
            "first": SimpleNamespace(model_dump=lambda: {"name": "first"}),
            "second": SimpleNamespace(model_dump=lambda: {"name": "second"}),
        },
    )

    assert ServeContext.get_problem_definition("dataset", "second") == {
        "name": "second"
    }
    with pytest.raises(ValueError, match="not found"):
        ServeContext.get_problem_definition("dataset", "missing")


def test_get_problem_definition_prefers_benchmark_then_sorted_first(monkeypatch):
    """Default problem definition selection should be deterministic."""
    monkeypatch.setattr(
        serve,
        "load_problem_definitions_from_disk",
        lambda _dataset_uri: {
            "zeta": SimpleNamespace(model_dump=lambda: {"name": "zeta"}),
            "PLAID_benchmark": SimpleNamespace(
                model_dump=lambda: {"name": "PLAID_benchmark"}
            ),
        },
    )
    assert ServeContext.get_problem_definition("dataset") == {"name": "PLAID_benchmark"}

    monkeypatch.setattr(
        serve,
        "load_problem_definitions_from_disk",
        lambda _dataset_uri: {
            "zeta": SimpleNamespace(model_dump=lambda: {"name": "zeta"}),
            "alpha": SimpleNamespace(model_dump=lambda: {"name": "alpha"}),
        },
    )
    assert ServeContext.get_problem_definition("dataset") == {"name": "alpha"}


def test_get_problem_definition_returns_only_available_definition(monkeypatch):
    """A single problem definition should be selected by default."""
    monkeypatch.setattr(
        serve,
        "load_problem_definitions_from_disk",
        lambda _dataset_uri: {
            "only": SimpleNamespace(model_dump=lambda: {"name": "only"})
        },
    )

    assert ServeContext.get_problem_definition("dataset") == {"name": "only"}


@pytest.mark.parametrize("return_code", [0, 3])
def test_run_server_until_process_exits_starts_and_stops_server(caplog, return_code):
    """The lifecycle helper should shut the server down after ParaView exits."""
    calls = []
    server = SimpleNamespace(
        serve_forever=lambda: calls.append("serve_forever"),
        shutdown=lambda: calls.append("shutdown"),
        server_close=lambda: calls.append("server_close"),
    )
    process = SimpleNamespace(wait=lambda: calls.append("wait") or return_code)

    assert serve._run_server_until_process_exits(server, process) == return_code
    assert ("ParaView exited with code 3" in caplog.text) is (return_code == 3)

    # serve_forever runs in a background thread: its position relative to the
    # other calls depends on thread scheduling, so only the lifecycle order of
    # the main-thread calls is asserted.
    assert "serve_forever" in calls
    main_thread_calls = [call for call in calls if call != "serve_forever"]
    assert main_thread_calls == ["wait", "shutdown", "server_close"]


def test_signal_group_does_nothing_on_windows(monkeypatch):
    """Windows has no process groups, nor ``os.killpg``."""
    monkeypatch.setattr(serve.sys, "platform", "win32")
    monkeypatch.delattr(serve.os, "killpg", raising=False)

    assert not serve._signal_group(SimpleNamespace(pid=1), 0)


def test_run_server_until_process_exits_terminates_on_keyboard_interrupt(monkeypatch):
    """KeyboardInterrupt should terminate ParaView and still close the server."""
    calls = []
    monkeypatch.setattr(serve, "_signal_group", lambda *_args: False)

    def wait(timeout=None):
        calls.append(("wait", timeout))
        if timeout is None:
            raise KeyboardInterrupt

    server = SimpleNamespace(
        serve_forever=lambda: None,
        shutdown=lambda: calls.append("shutdown"),
        server_close=lambda: calls.append("server_close"),
    )
    process = SimpleNamespace(
        wait=wait,
        terminate=lambda: calls.append("terminate"),
    )

    assert serve._run_server_until_process_exits(server, process) == 0

    assert "terminate" in calls
    assert ("wait", 5) in calls
    assert calls[-2:] == ["shutdown", "server_close"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGTERM to ignore")
def test_keyboard_interrupt_kills_process_ignoring_sigterm(monkeypatch):
    """A ParaView that ignores SIGTERM must not outlive the server."""
    code = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "print('ready', flush=True); time.sleep(60)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE
    ) as process:
        try:
            assert process.stdout.readline().strip() == b"ready"
            real_wait = process.wait
            timeouts = []

            def wait(timeout=None):
                timeouts.append(timeout)
                if len(timeouts) == 1:
                    raise KeyboardInterrupt
                return real_wait(timeout=0.2 if timeout else None)

            monkeypatch.setattr(process, "wait", wait)
            server = SimpleNamespace(
                serve_forever=lambda: None,
                shutdown=lambda: None,
                server_close=lambda: None,
            )
            serve._run_server_until_process_exits(server, process)
            assert timeouts == [None, 5, None]
            assert process.returncode == -signal.SIGKILL
        finally:
            process.kill()


def test_run_server_until_process_exits_kills_process_on_error(monkeypatch):
    """Unexpected lifecycle errors should kill ParaView and close the server."""
    calls = []
    monkeypatch.setattr(serve, "_signal_group", lambda *_args: False)

    server = SimpleNamespace(
        serve_forever=lambda: None,
        shutdown=lambda: calls.append("shutdown"),
        server_close=lambda: calls.append("server_close"),
    )
    process = SimpleNamespace(
        wait=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        kill=lambda: calls.append("kill"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        serve._run_server_until_process_exits(server, process)

    assert calls == ["kill", "shutdown", "server_close"]


@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
def test_main_runs_server_until_interrupted(monkeypatch, stop_signal, tmp_path):
    """The CLI entry point should run a server and close it when interrupted."""
    calls = []

    class FakeServer:
        def __init__(self, address, context, allowed_hosts):
            self.server_port = address[1]
            calls.append(("init", address, context.default_dataset_uri, allowed_hosts))

        def serve_forever(self):
            calls.append("serve_forever")
            signal.raise_signal(stop_signal)

        def server_close(self):
            calls.append("server_close")

    monkeypatch.setattr(serve, "_ServeHTTPServer", FakeServer)

    dataset = str(tmp_path)
    argv = ["--host", "0.0.0.0", "--port", "0", "--dataset", dataset]
    argv += ["--allowed-host", "node1", "--allowed-host", "node1.lan"]
    assert serve.main(argv) == 0
    assert calls == [
        ("init", ("0.0.0.0", 0), dataset, ["node1", "node1.lan"]),
        "serve_forever",
        "server_close",
    ]


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_main_rejects_invalid_dataset_before_binding(tmp_path, capsys, kind):
    """A missing or non-directory --dataset fails fast without a traceback."""
    path = tmp_path / ("missing" if kind == "missing" else "file")
    if kind == "file":
        path.write_text("not a dataset")

    with pytest.raises(SystemExit) as error:
        serve.main(["--port", "0", "--dataset", str(path)])

    assert error.value.code == 2
    assert f"--dataset directory does not exist: {path}" in capsys.readouterr().err


def test_main_reports_busy_port_without_traceback(tmp_path, caplog):
    """An occupied port is reported as a concise error and a nonzero status."""
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        assert serve.main(["--port", str(port), "--dataset", str(tmp_path)]) == 1

    assert f"Cannot listen on 127.0.0.1:{port}" in caplog.text


@pytest.mark.parametrize("argv", [[], ["--dataset", "data", "--root", "datasets"]])
def test_main_requires_one_dataset_source(argv):
    """The server needs exactly one of --dataset and --root."""
    with pytest.raises(SystemExit):
        serve.main(argv)


@pytest.mark.parametrize("return_code", [0, 3])
def test_main_runs_until_paraview_process_exits(monkeypatch, return_code, tmp_path):
    """ParaView mode should launch the plugin and use process-bound serving."""
    calls = []
    process = object()

    class FakeServer:
        def __init__(self, address, context, allowed_hosts):  # noqa: ARG002
            self.server_port = address[1]
            self.server_address = ("192.0.2.7", address[1])
            calls.append(("init", address, context.default_dataset_uri))

    monkeypatch.setattr(serve, "_ServeHTTPServer", FakeServer)
    monkeypatch.setattr(
        serve,
        "_run_server_until_process_exits",
        lambda server, pv_process: (
            calls.append(("run_until_exit", server, pv_process)) or return_code
        ),
    )
    monkeypatch.setattr(
        "plaid.cli.paraview_plugin.run_paraview_with_plugin_client_server",
        lambda port, host, process_group: (
            calls.append(("launch", port, host, process_group)) or process
        ),
    )

    dataset = str(tmp_path)
    argv = ["--port", "8123", "--dataset", dataset, "--ParaViewRun"]
    assert serve.main(argv) == return_code
    assert calls[0] == ("init", ("127.0.0.1", 8123), dataset)
    assert calls[1] == ("launch", 8123, "192.0.2.7", 0)
    assert calls[2][0] == "run_until_exit"
    assert calls[2][2] is process


def test_main_closes_server_when_paraview_cannot_launch(monkeypatch, tmp_path):
    """A failed ParaView launch must release the bound data API port."""
    calls = []

    class FakeServer:
        """Record server cleanup after a launch failure."""

        def __init__(self, address, context, allowed_hosts):  # noqa: ARG002
            self.server_port = address[1]
            self.server_address = address
            calls.append(("bind", context.default_dataset_uri))

        def server_close(self):
            """Record socket closure."""
            calls.append("close")

    def fail(port, **_kwargs):
        """Simulate ParaView not being installed."""
        calls.append(("launch", port))
        raise OSError("ParaView not found")

    monkeypatch.setattr(serve, "_ServeHTTPServer", FakeServer)
    monkeypatch.setattr(
        "plaid.cli.paraview_plugin.run_paraview_with_plugin_client_server", fail
    )

    dataset = str(tmp_path)
    with pytest.raises(OSError, match="ParaView not found"):
        serve.main(["--port", "8123", "--dataset", dataset, "--ParaViewRun"])
    assert calls == [("bind", dataset), ("launch", 8123), "close"]


def test_malformed_origin_is_refused():
    """A page address that cannot be parsed is not one of the server."""
    assert not serve._is_allowed_request(["localhost"], "http://[", {"localhost"})


def _write_dataset(path: Path, backend: str, value: float) -> None:
    """Write a dataset whose constant, variable and definition depend on ``value``.

    The number of samples is ``value`` too.
    """

    def build(index: int) -> Sample:
        sample = Sample()
        sample.add_global("constant", value)
        sample.add_global("variable", value + index / 10)
        return sample

    definition = ProblemDefinition(
        input_features=["Global/constant"],
        output_features=[f"Global/v{value}"],
        train_split={"train": "all"},
        test_split={"train": "all"},
    )
    save_to_disk(
        path,
        sample_constructor=build,
        ids={"train": list(range(int(value)))},
        backend=backend,
        pb_defs={"main": definition},
        overwrite=True,
    )


def _served_versions(context: ServeContext) -> dict[str, float]:
    """Return the version of the dataset seen by each kind of reply."""

    def post(path, **payload):
        status, reply = _post_without_network(context, path, payload)
        assert status == 200, reply
        return reply

    (sample,) = post("/samples", sample_ids=[1])["samples"]
    sample = sample_from_json_payload(sample)
    (feature,) = post("/problem_definition")["output_features"]
    return {
        "constant": float(sample.get_global("constant")),
        "variable": float(sample.get_global("variable")) - 0.1,
        "infos": post("/infos")["num_samples"]["train"],
        "problem_definition": float(feature.removeprefix("Global/v")),
    }


@pytest.mark.parametrize("backend", ["cgns", "zarr", "hf_datasets"])
def test_replaced_dataset_is_served_entirely(tmp_path, backend):
    """After ``overwrite=True``, no reply keeps data of the old dataset."""
    if sys.platform == "win32" and backend != "cgns":
        pytest.skip("Windows cannot replace a dataset that is still loaded")
    context = ServeContext(default_dataset_uri=str(tmp_path / "data"))
    for value in (2.0, 5.0):
        _write_dataset(tmp_path / "data", backend, value)
        assert _served_versions(context) == pytest.approx(
            {
                "constant": value,
                "variable": value,
                "infos": value,
                "problem_definition": value,
            }
        )


def test_dataset_is_loaded_again_only_when_replaced(monkeypatch, tmp_path):
    """The cache is kept as long as the dataset is the same."""
    loads = []

    def load(path):
        loads.append(path)
        return init_from_disk(path)

    init_from_disk = serve.init_from_disk
    monkeypatch.setattr(serve, "init_from_disk", load)
    _write_dataset(tmp_path / "data", "cgns", 2.0)
    context = ServeContext(default_dataset_uri=str(tmp_path / "data"))
    for _ in range(3):
        _served_versions(context)
    assert len(loads) == 1
    _write_dataset(tmp_path / "data", "cgns", 3.0)
    for _ in range(3):
        _served_versions(context)
    assert len(loads) == 2


@pytest.mark.parametrize("fails", [False, True])
def test_dataset_replaced_during_a_read_is_read_again(tmp_path, fails):
    """A reply never mixes two versions, and a read broken by the change is retried."""
    path = tmp_path / "data"
    _write_dataset(path, "cgns", 2.0)
    context = ServeContext(default_dataset_uri=str(path))
    store = context._get_store(str(path))
    real = store.converterdict["train"]
    reads = []

    def to_plaid(dataset, sample_id):
        sample = real.to_plaid(dataset, sample_id)
        reads.append(sample_id)
        if len(reads) == 1:
            _write_dataset(path, "cgns", 3.0)
            if fails:
                raise OSError("file removed")
        return sample

    store.converterdict["train"] = SimpleNamespace(to_plaid=to_plaid)
    samples = context.get_sample_objects(str(path), "train", [0, 1])
    assert [float(sample.get_global("constant")) for sample in samples] == [3.0, 3.0]


def test_problem_definitions_replaced_during_a_read_are_read_again(
    monkeypatch, tmp_path
):
    """The files of the definitions come from one version."""
    path = tmp_path / "data"
    _write_dataset(path, "cgns", 2.0)
    read = serve.load_problem_definitions_from_disk
    reads = []

    def load(uri):
        definitions = read(uri)
        reads.append(uri)
        if len(reads) == 1:
            _write_dataset(path, "cgns", 3.0)
        return definitions

    monkeypatch.setattr(serve, "load_problem_definitions_from_disk", load)
    definition = ServeContext.get_problem_definition(str(path))
    assert definition["output_features"] == ["Global/v3.0"]


def test_dataset_version_of_an_invalid_path():
    """``Path.resolve`` accepts NUL characters on Windows since Python 3.13."""
    assert serve._dataset_version("nul\0byte") is None


@pytest.fixture
def short_tmp_path() -> Generator[Path, None, None]:
    """Temporary folder with a short path, also on macOS."""
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        yield Path(folder)


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows cannot replace a dataset being read"
)
def test_concurrent_requests_get_one_version(short_tmp_path):
    """Threads reading during replacements get whole samples of one version."""
    path = short_tmp_path / "data"
    _write_dataset(path, "cgns", 2.0)
    context = ServeContext(default_dataset_uri=str(path))
    stop = threading.Event()
    seen: list[list[tuple[float, float]]] = []
    errors: list[Exception] = []

    def read():
        while not stop.is_set():
            try:
                samples = context.get_sample_objects(str(path), "train", [0, 1])
            except ValueError as error:
                # Between the removal of the old version and the arrival of the new one.
                if str(error) != "Dataset is not available":
                    errors.append(error)
            except Exception as error:  # noqa: BLE001 - reported by the main thread
                errors.append(error)
            else:
                seen.append(
                    [
                        (
                            float(s.get_global("constant")),
                            float(s.get_global("variable")),
                        )
                        for s in samples
                    ]
                )

    threads = [threading.Thread(target=read) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        for value in (3.0, 4.0, 5.0, 6.0):
            _write_dataset(path, "cgns", value)
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=30)
    assert errors == []
    assert seen
    for (first, variable0), (second, variable1) in seen:
        assert first == second == variable0 == pytest.approx(variable1 - 0.1)


@pytest.mark.parametrize("path", ["/problem_definition", "/infos", "/health"])
@pytest.mark.parametrize(
    ("header", "message"),
    [
        (b"Transfer-Encoding: chunked", "Content-Length"),
        (b"Content-Length: " + b"9" * 5000, "Content-Length"),
        (b"Content-Length: -5", "Content-Length"),
        (b"Content-Length: many", "Content-Length"),
    ],
    ids=["chunked", "huge", "negative", "text"],
)
def test_bodies_of_unknown_size_are_refused(monkeypatch, path, header, message):
    """A body that cannot be read is a client error, not an empty request."""
    monkeypatch.setattr(
        ServeContext, "get_problem_definition", staticmethod(lambda *_a, **_k: {})
    )
    status, payload = _reply_to(
        b"POST "
        + path.encode()
        + b" HTTP/1.1\r\nHost: localhost\r\n"
        + header
        + b"\r\n\r\n"
        b'14\r\n{"problem_definition\r\n0\r\n\r\n'
    )
    assert status == 400
    assert message in payload["error"]


@pytest.mark.parametrize("method", [b"GET", b"POST"])
def test_malformed_address_is_refused(method):
    """An address that cannot be parsed gets a reply."""
    status, payload = _reply_to(
        method + b" http://[ HTTP/1.1\r\nHost: localhost\r\n\r\n"
    )
    assert status == 400
    assert "error" in payload


@pytest.fixture()
def fake_paraview(tmp_path) -> Generator[Path, None, None]:
    """Write a launch script that starts a fake ParaView as a child process.

    The fake ParaView writes its PID and address of the server in ``started``.
    """
    started = tmp_path / "started"
    program = tmp_path / "program.py"
    program.write_text(
        "import os, pathlib, signal, sys, time\n"
        "if os.environ.get('FAKE_IGNORES_SIGTERM'):\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "text = ' '.join([str(os.getpid()), os.environ['PLAID_HOST'],"
        " os.environ['PLAID_PORT']])\n"
        f"path = pathlib.Path({str(started)!r})\n"
        "path.with_suffix('.tmp').write_text(text)\n"
        "path.with_suffix('.tmp').rename(path)\n"
        "time.sleep(60)\n"
    )
    script = tmp_path / "paraview.sh"
    # Without ``exec``, the shell stays the parent of ParaView.
    script.write_text(f"#!/bin/sh\n'{sys.executable}' '{program}'\nexit 0\n")
    script.chmod(0o755)
    yield script
    if started.exists():
        with suppress(ProcessLookupError):
            os.kill(int(started.read_text().split()[0]), signal.SIGKILL)


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(condition, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no process groups")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_stopped_server_stops_paraview_started_by_a_script(
    monkeypatch, tmp_path, fake_paraview, name
):
    """No ParaView outlives the server, and it was given the address of this server."""
    monkeypatch.setenv("PARAVIEW_EXEC", str(fake_paraview))
    monkeypatch.setenv("PLAID_HOST", "other.example")
    started = tmp_path / "started"
    command = [sys.executable, "-m", "plaid.cli.serve", "--dataset", str(tmp_path)]
    command += ["--port", "0", "--ParaViewRun"]
    log_path = tmp_path / "log"
    with log_path.open("w") as log, subprocess.Popen(command, stderr=log) as server:
        try:
            _wait_until(started.exists)
            pid, host, port = started.read_text().split()
            server.send_signal(getattr(signal, name))
            server.wait(timeout=30)
        finally:
            server.kill()
    text = log_path.read_text()
    assert server.returncode == 0, text
    assert host == "127.0.0.1"
    assert int(port) > 0
    assert f"listening on http://{host}:{port}\n" in text
    _wait_until(lambda: not _is_running(int(pid)), timeout=5)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no process groups")
@pytest.mark.parametrize("second_interrupt", [False, True])
def test_paraview_ignoring_sigterm_behind_a_script_is_killed(
    monkeypatch, tmp_path, fake_paraview, second_interrupt
):
    """The script stops at once, but ParaView needs the time limit or a second Ctrl-C."""
    monkeypatch.setenv("FAKE_IGNORES_SIGTERM", "1")
    monkeypatch.setenv("PLAID_HOST", "")
    monkeypatch.setenv("PLAID_PORT", "0")
    started = tmp_path / "started"
    monkeypatch.setattr(serve, "STOP_TIMEOUT", 30 if second_interrupt else 0.5)
    with subprocess.Popen([fake_paraview], process_group=0) as process:
        _wait_until(started.exists)
        pid = int(started.read_text().split()[0])
        if second_interrupt:
            timer = threading.Timer(1, signal.raise_signal, [signal.SIGINT])
            timer.start()
        start = time.monotonic()
        serve._stop_process(process)
        assert time.monotonic() - start < 15
        _wait_until(lambda: not _is_running(pid), timeout=5)


def test_stop_process_delegates_without_signaling_windows_pid(monkeypatch):
    """A Windows wrapper is stopped through its own process methods."""
    monkeypatch.setattr(
        serve.os,
        "killpg",
        lambda *_: pytest.fail("a Windows PID must not be used as a process group"),
        raising=False,
    )
    calls = []

    class WindowsProcess:
        uses_process_group = False

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            return 0

        def kill(self):
            calls.append("kill")

    serve._stop_process(WindowsProcess())
    assert calls[0] == "terminate"
    assert calls[1][0] == "wait"


@pytest.mark.parametrize(
    ("bind_host", "contacted"),
    [("0.0.0.0", "127.0.0.1"), ("", "127.0.0.1"), ("localhost", "127.0.0.1")],
)
def test_paraview_contacts_an_address_of_the_server(
    monkeypatch, bind_host, contacted, tmp_path
):
    """The bind address is not always an address that a client can reach."""
    launched = []

    def launch(port, host, process_group):  # noqa: ARG001 - launcher keywords
        launched.append(host)
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(
        "plaid.cli.paraview_plugin.run_paraview_with_plugin_client_server", launch
    )
    argv = [
        "--host",
        bind_host,
        "--port",
        "0",
        "--dataset",
        str(tmp_path),
        "--ParaViewRun",
    ]
    assert serve.main(argv) == 0
    assert launched == [contacted]


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_samples_are_selected_by_id_when_some_are_missing(tmp_path, backend):
    """A dataset downloaded in part keeps the original sample IDs."""
    path = tmp_path / "data"
    _write_dataset(path, backend, 4.0)
    for missing in (0, 2):
        shutil.rmtree(path / "data" / "train" / f"sample_{missing:09d}")
    context = ServeContext(default_dataset_uri=str(path))
    samples = context.get_sample_objects(str(path), "train", [3, 1])
    assert [float(sample.get_global("variable")) for sample in samples] == [4.3, 4.1]
    status, payload = _post_without_network(context, "/samples", {"sample_ids": [2, 3]})
    assert status == 400
    assert payload == {"error": "Unknown sample_ids for split 'train': [2]"}


def test_endless_body_is_not_read_forever(monkeypatch):
    """The server stops reading a refused body after a limit."""
    assert serve.MAX_DISCARDED_BYTES == 100 * 1024 * 1024
    monkeypatch.setattr(serve, "MAX_DISCARDED_BYTES", 3 * 1024 * 1024)
    client, server_side = socket.socketpair()
    server = SimpleNamespace(context=ServeContext(), allowed_hosts={"localhost"})
    handler = threading.Thread(
        target=serve._Handler, args=(server_side, ("test", 0), server), daemon=True
    )

    def send():
        with suppress(OSError):
            client.sendall(
                b"POST /infos HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Length: 999999999999\r\n\r\n"
            )
            while True:
                client.sendall(b"x" * 65536)

    sender = threading.Thread(target=send, daemon=True)
    with client, server_side:
        sender.start()
        handler.start()
        handler.join(timeout=10)
        stopped = not handler.is_alive()
        client.shutdown(socket.SHUT_RDWR)
    sender.join(timeout=10)
    assert stopped
    assert not sender.is_alive()
