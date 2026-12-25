"""Authentication and URL handling of Zarr streaming from Hugging Face Hub."""

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import huggingface_hub.utils._headers as hf_headers
import pytest

import plaid.storage.zarr.reader as zarr_reader

_FAKE_TOKEN = "hf_fake_token"


@pytest.fixture(autouse=True)
def _isolate_hf_environment(monkeypatch):
    for name in (
        "HF_ENDPOINT",
        "HF_TOKEN",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_OIDC_RESOURCE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(hf_headers.constants, "ENDPOINT", "https://huggingface.co")
    monkeypatch.setattr(
        hf_headers.constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        "https://huggingface.co/{repo_id}/resolve/{revision}/{filename}",
    )
    monkeypatch.setattr(hf_headers.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)


def _capture_requests(monkeypatch):
    calls = []

    def fake_get_mapper(url, **kwargs):
        calls.append((url, kwargs))
        return (url, kwargs)

    class FakeStore:
        @classmethod
        def from_mapper(cls, mapper, read_only=False):  # noqa: ARG003
            return mapper

    monkeypatch.setattr(zarr_reader.fsspec, "get_mapper", fake_get_mapper)
    monkeypatch.setattr(zarr_reader, "_RemoteArrayStore", FakeStore)

    def fake_open(store, **kwargs):
        assert kwargs["mode"] == "r"
        return store

    monkeypatch.setattr(zarr_reader.zarr, "open", fake_open)
    return calls


def test_zarr_streaming_sends_hf_headers(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", _FAKE_TOKEN)
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/")
    calls = _capture_requests(monkeypatch)

    samples = list(
        zarr_reader.sample_generator("org/ds", "train", [3], ["Base/Zone/Field"])
    )

    assert len(samples) == 1
    ((url, options),) = calls
    assert url == (
        "https://mirror.example/datasets/org/ds/resolve/main/"
        "data/train/sample_000000003/Base__Zone__Field"
    )
    assert options["headers"]["authorization"] == f"Bearer {_FAKE_TOKEN}"
    assert "user-agent" in options["headers"]


def test_zarr_streaming_stays_anonymous_without_a_token(monkeypatch):
    monkeypatch.setattr(hf_headers, "get_token", lambda: None)
    calls = _capture_requests(monkeypatch)

    list(zarr_reader.sample_generator("org/ds", "train", [0], ["Global/index"]))

    ((url, options),) = calls
    assert url.startswith("https://huggingface.co/datasets/org/ds/")
    assert "authorization" not in options["headers"]


def test_zarr_streaming_respects_disable_implicit_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", _FAKE_TOKEN)
    monkeypatch.setattr(hf_headers.constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    calls = _capture_requests(monkeypatch)

    list(zarr_reader.sample_generator("org/ds", "train", [0], ["Global/index"]))

    ((_, options),) = calls
    assert "authorization" not in options["headers"]


def test_zarr_streaming_authenticates_missing_feature_check(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", _FAKE_TOKEN)
    calls = _capture_requests(monkeypatch)

    groups = []

    def missing(*_args, **_kwargs):
        raise zarr_reader.zarr.errors.NodeNotFoundError("missing")

    def open_group(mapper, **kwargs):
        groups.append((mapper, kwargs["mode"]))

    monkeypatch.setattr(zarr_reader.zarr, "open", missing)
    monkeypatch.setattr(zarr_reader.zarr, "open_group", open_group)

    assert list(
        zarr_reader.sample_generator("org/ds", "train", [0], ["Global/index"])
    ) == [{}]
    assert [options["headers"]["authorization"] for _, options in calls] == [
        f"Bearer {_FAKE_TOKEN}",
        f"Bearer {_FAKE_TOKEN}",
    ]
    assert calls[1][0].endswith("data/train/sample_000000000")
    assert groups and groups[0][1] == "r"


def test_zarr_streaming_rejects_hf_endpoint_in_public_api(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example")
    with pytest.raises(RuntimeError, match="private mirror"):
        zarr_reader.init_datasetdict_streaming_from_hub("org/ds")


def test_zarr_streaming_drops_authorization_on_cross_origin_redirect(monkeypatch):
    first_authorizations = []
    second_authorizations = []

    class SecondOriginHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            second_authorizations.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    second = ThreadingHTTPServer(("127.0.0.1", 0), SecondOriginHandler)
    second.daemon_threads = True
    second_port = second.server_address[1]
    second_thread = threading.Thread(target=second.serve_forever, daemon=True)
    second_thread.start()

    class FirstOriginHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            first_authorizations.append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{second_port}/redirected")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    first = ThreadingHTTPServer(("127.0.0.1", 0), FirstOriginHandler)
    first.daemon_threads = True
    first_port = first.server_address[1]
    first_thread = threading.Thread(target=first.serve_forever, daemon=True)
    first_thread.start()

    def fake_open(store, **kwargs):
        assert kwargs["mode"] == "r"

        async def fetch():
            try:
                return await store.fs._cat_file(store.path)
            finally:
                if store.fs._session is not None:
                    await store.fs._session.close()

        return asyncio.run(fetch())

    try:
        monkeypatch.setenv("HF_TOKEN", _FAKE_TOKEN)
        monkeypatch.setenv("HF_ENDPOINT", f"http://127.0.0.1:{first_port}")
        monkeypatch.setattr(zarr_reader.zarr, "open", fake_open)

        samples = list(
            zarr_reader.sample_generator("org/ds", "train", [0], ["Global/index"])
        )
    finally:
        first.shutdown()
        first.server_close()
        second.shutdown()
        second.server_close()

    assert samples == [{"Global/index": b"ok"}]
    assert first_authorizations == [f"Bearer {_FAKE_TOKEN}"]
    assert second_authorizations == [None]
