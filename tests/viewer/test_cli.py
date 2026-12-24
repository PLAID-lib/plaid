"""Tests for the viewer CLI parser that do not start the VTK/trame runtime."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import pytest

from plaid.viewer import cli as cli_mod
from plaid.viewer.cli import _build_parser


@pytest.fixture(autouse=True)
def restore_log_level():
    """Undo the log level that ``main`` sets, which other tests would inherit."""
    logger = logging.getLogger("plaid")
    level = logger.level
    yield
    logger.setLevel(level)


def test_build_parser_defaults() -> None:
    args = _build_parser().parse_args([])

    assert args.datasets_root is None
    assert args.browse_roots is None
    assert args.disable_root_change is False
    assert args.dataset_id is None
    assert args.disable_dataset_change is False
    assert args.host == "127.0.0.1"
    assert args.port == 8080
    assert args.allowed_host == []
    assert args.hub_repo is None


def test_build_parser_accepts_all_options(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    browse_a = tmp_path / "a"
    browse_b = tmp_path / "b"

    args = _build_parser().parse_args(
        [
            "--datasets-root",
            str(datasets_root),
            "--browse-roots",
            str(browse_a),
            str(browse_b),
            "--disable-root-change",
            "--dataset-id",
            "dataset-b",
            "--disable-dataset-change",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--hub-repo",
            "org/one",
            "--hub-repo",
            "org/two",
        ]
    )

    assert args.datasets_root == datasets_root
    assert args.browse_roots == [browse_a, browse_b]
    assert args.disable_root_change is True
    assert args.dataset_id == "dataset-b"
    assert args.disable_dataset_change is True
    assert args.host == "0.0.0.0"
    assert args.port == 9000
    assert args.hub_repo == ["org/one", "org/two"]


def test_main_wires_services_without_starting_real_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, object]] = []

    class FakeCache:
        def __init__(self):
            calls.append(("cache", None))
            self.path = tmp_path / "cache-root"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append(("cache-exit", exc_type))

    class FakeDatasetService:
        def __init__(self, config):
            self.config = config
            calls.append(("dataset-root", config.datasets_root))
            calls.append(("allow-root-change", config.allow_root_change))
            calls.append(("initial-dataset-id", config.initial_dataset_id))
            calls.append(("allow-dataset-change", config.allow_dataset_change))
            calls.append(("hosts", (config.host, config.allowed_hosts)))

        def add_hub_dataset(self, repo_id: str) -> str:
            calls.append(("hub", repo_id))
            if repo_id == "bad/repo":
                raise ValueError("bad")
            return repo_id

    class FakeArtifactService:
        def __init__(self, _dataset_service, cache_path):
            calls.append(("artifact-cache", cache_path))

    class FakeServer:
        def start(
            self, *, host: str, port: int, open_browser: bool, timeout: int
        ) -> None:
            calls.append(("start", (host, port, open_browser, timeout)))

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "plaid.viewer.trame_app.server" and "_reroute_c_stderr" in fromlist:
            return type(
                "ServerModule",
                (),
                {"_reroute_c_stderr": lambda: calls.append(("stderr", None))},
            )
        if name == "plaid.viewer.trame_app.server" and "build_server" in fromlist:
            return type(
                "ServerModule", (), {"build_server": lambda _ds, _as: FakeServer()}
            )
        return real_import(name, globals, locals, fromlist, level)

    real_import = __import__
    monkeypatch.setattr(cli_mod, "CacheRoot", FakeCache)
    monkeypatch.setattr(cli_mod, "PlaidDatasetService", FakeDatasetService)
    monkeypatch.setattr(cli_mod, "ParaviewArtifactService", FakeArtifactService)
    monkeypatch.setattr(
        cli_mod, "get_last_datasets_root", lambda: tmp_path / "persisted"
    )
    monkeypatch.setattr("builtins.__import__", fake_import)

    assert (
        cli_mod.main(
            [
                "--host",
                "0.0.0.0",
                "--port",
                "9001",
                "--allowed-host",
                "node1",
                "--allowed-host",
                "node1.lan",
                "--disable-root-change",
                "--dataset-id",
                "dataset-b",
                "--disable-dataset-change",
                "--hub-repo",
                "org/repo",
                "--hub-repo",
                "bad/repo",
            ]
        )
        == 0
    )

    assert ("stderr", None) in calls
    assert ("dataset-root", tmp_path / "persisted") in calls
    assert ("allow-root-change", False) in calls
    assert ("initial-dataset-id", "dataset-b") in calls
    assert ("allow-dataset-change", False) in calls
    assert ("hosts", ("0.0.0.0", ("node1", "node1.lan"))) in calls
    assert ("hub", "org/repo") in calls
    assert ("hub", "bad/repo") in calls
    assert ("artifact-cache", tmp_path / "cache-root") in calls
    assert ("start", ("0.0.0.0", 9001, False, 0)) in calls


def test_main_keeps_the_log_when_c_libraries_are_silenced(tmp_path: Path) -> None:
    """Errors of the handlers reach the console, messages of HDF5 do not."""
    code = (
        "import logging, os, types\n"
        "from plaid.viewer import cli\n"
        "from plaid.viewer.trame_app import server\n"
        "def start(**_kwargs):\n"
        "    logging.getLogger('plaid').error('handler failed')\n"
        "    logging.getLogger('plaid').info('handler ran')\n"
        "    logging.getLogger('trame_server').info('trame detail')\n"
        "    os.write(2, b'from C')\n"
        "server.build_server = lambda *_args: types.SimpleNamespace(start=start)\n"
        f"cli.main(['--datasets-root', {str(tmp_path)!r}])\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert process.returncode == 0, process.stderr
    assert "handler failed" in process.stderr
    assert "handler ran" in process.stderr
    assert "trame detail" not in process.stderr
    assert "from C" not in process.stderr


@pytest.mark.parametrize("missing", ["trame", "trame_plotly", "trame_vtk", "vtk"])
def test_main_tells_how_to_install_the_extra(missing: str) -> None:
    """Without the ``viewer`` extra, the command gives no traceback."""
    code = (
        "import sys\n"
        f"sys.modules[{missing!r}] = None\n"
        "from plaid.viewer.cli import main\n"
        "main([])\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert process.returncode == 1
    assert 'pip install "plaid[viewer]"' in process.stderr
    assert "Traceback" not in process.stderr


def test_main_without_the_extra_exits_with_a_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "vtk", None)
    with pytest.raises(SystemExit, match=r'pip install "plaid\[viewer\]"'):
        cli_mod.main([])
