"""Tests of the documented examples, without network access."""

import importlib
import multiprocessing as mp
import runpy
import socket
import threading
import warnings
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pytest

from plaid import ProblemDefinition, Sample
from plaid.cli import serve
from plaid.storage import save_to_disk
from plaid.utils import process_client
from plaid.utils.sample_json import sample_from_json_payload, sample_to_json_payload

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
_INPUT = "Global/P"
_OUTPUT = "Base_2_2/Zone/VertexFields/U"


class _SquareHandler(serve._Handler):
    """``plaid-serve`` with a ``/process`` route that sets ``U = P**2``."""

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/process":
            super().do_POST()
            return
        payload = serve._parse_optional_request_payload(self)
        sample = sample_from_json_payload(payload["sample"])
        pressure = sample.get_feature_by_path(_INPUT)
        sample.update_feature_by_path(_OUTPUT, np.full(3, pressure[0] ** 2))
        self._send_json({"samples": [sample_to_json_payload(sample)]})


def _build_sample(_: int) -> Sample:
    sample = Sample()
    sample.init_base(2, 2, "Base_2_2")
    sample.init_zone(np.array([[3, 0, 0]]), zone="Zone", base="Base_2_2")
    sample.add_global("P", -42.0)
    sample.add_field("U", np.zeros(3), zone="Zone", base="Base_2_2")
    return sample


@pytest.fixture()
def process_port(tmp_path: Path) -> Generator[int, None, None]:
    """Serve a one-sample dataset and yield the port of the server."""
    dataset = tmp_path / "dataset"
    save_to_disk(
        dataset,
        _build_sample,
        {"train": [0]},
        backend="cgns",
        pb_defs={
            "pb": ProblemDefinition(
                input_features=[_INPUT],
                output_features=[_OUTPUT],
                train_split={"train": "all"},
                test_split={"train": "all"},
            )
        },
    )
    # WSL can refuse connections to a server bound to port 0.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = serve._ServeHTTPServer(
        ("127.0.0.1", port), serve.ServeContext(default_dataset_uri=str(dataset))
    )
    server.RequestHandlerClass = _SquareHandler
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_client_server_example(process_port: int, monkeypatch) -> None:
    """The client-server example runs, and its cost function follows its input."""
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", plt.close)
    monkeypatch.setenv("no_proxy", "*")
    client = process_client.PlaidClient("127.0.0.1", process_port)
    monkeypatch.setattr(process_client, "PlaidClient", lambda host, port: client)  # noqa: ARG005

    example = runpy.run_path(str(_EXAMPLES / "client_server" / "simple_process.py"))

    assert example["cost_function"]([-45]) == pytest.approx(2025.0)
    np.testing.assert_allclose(example["y"], example["x"] ** 2)
    assert example["sample"].get_feature_by_path(_INPUT).dtype == np.float64


def test_downloadable_examples_load_first_sample(monkeypatch) -> None:
    """The module imports without warning, and its worker fills a real queue."""
    from plaid import downloadable_examples

    # beartype only warns at import about an annotation that it cannot check.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        importlib.reload(downloadable_examples)

    class FakeConverter:
        def sample_to_plaid(self, hf_sample: int) -> Sample:
            return _build_sample(hf_sample)

    monkeypatch.setattr(
        downloadable_examples,
        "init_streaming_from_hub",
        lambda repo_id: ({"train": [0]}, {"train": FakeConverter()}),  # noqa: ARG005
    )
    queue = mp.Queue(maxsize=1)
    downloadable_examples._load_first_sample("owner/name", queue)

    assert queue.get(timeout=30).get_global_names() == ["P"]
