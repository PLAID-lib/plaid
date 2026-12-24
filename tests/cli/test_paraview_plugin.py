"""Tests for the ParaView plugin CLI helper module."""

import ast
import importlib.util
import json
import os
import socket
import sys
from pathlib import Path
from subprocess import Popen
from types import SimpleNamespace
from typing import Any, Optional
from urllib import error, request

import pytest

from plaid.cli import paraview_plugin


@pytest.fixture(autouse=True)
def _no_paraview_exec(monkeypatch):
    """Ignore the ParaView of the machine that runs the tests."""
    monkeypatch.delenv("PARAVIEW_EXEC", raising=False)


@pytest.fixture
def local_process():
    """Yield a real local process and reap it after the launcher test."""
    with Popen([sys.executable, "-c", "pass"]) as process:
        yield process


def test_get_paraview_plugin_path_returns_module_directory():
    """The plugin path points to the directory containing the helper module."""
    plugin_path = paraview_plugin.get_ParaView_plugin_path()

    assert plugin_path == Path(paraview_plugin.__file__).parent


def test_convert_wsl_to_win_uses_wslpath(monkeypatch):
    """WSL path conversion delegates to wslpath and strips its output."""
    calls = []

    def fake_run(args, capture_output, text, check):
        calls.append(
            {
                "args": args,
                "capture_output": capture_output,
                "text": text,
                "check": check,
            }
        )
        return SimpleNamespace(stdout="Z:\\Users\\me\\plugin\r\n")

    monkeypatch.setattr(paraview_plugin.subprocess, "run", fake_run)

    assert (
        paraview_plugin.convert_wsl_to_win("/mnt/z/Users/me/plugin")
        == "Z:\\Users\\me\\plugin"
    )
    assert calls == [
        {
            "args": ["wslpath", "-w", "/mnt/z/Users/me/plugin"],
            "capture_output": True,
            "text": True,
            "check": True,
        }
    ]


def test_get_paraview_plugin_path_one_file_writes_bundled_plugin(
    monkeypatch,
    tmp_path,
):
    """The bundled plugin should include helper modules in a temporary file."""
    monkeypatch.setattr(paraview_plugin.tempfile, "mkdtemp", lambda: str(tmp_path))

    plugin_directory = paraview_plugin.get_ParaView_plugin_path_one_file()

    plugin_file = Path(plugin_directory) / "PlaidParaViewPlugin.py"
    content = plugin_file.read_text()
    assert Path(plugin_directory) == tmp_path
    assert plugin_file.exists()
    assert "# ##INCLUDE PLACEHOLDER##" not in content
    assert "def CGNSTreeToVtk" in content
    assert "def cgns_tree_to_json_payload" in content
    assert "self.ensure_3D_points = False" in content
    assert "from __future__ import annotations" not in content


def test_get_paraview_plugin_path_one_file_uses_provided_directory(tmp_path):
    """Write the bundled plugin into a caller-provided directory."""
    plugin_directory = paraview_plugin.get_ParaView_plugin_path_one_file(tmp_path)

    assert plugin_directory == str(tmp_path)
    assert (tmp_path / "PlaidParaViewPlugin.py").is_file()


def test_run_paraview_with_plugin_sets_environment(
    monkeypatch, tmp_path, local_process
):
    """Launching ParaView should pass plugin-related environment variables."""
    calls = []

    def fake_popen(args, env, stdin, process_group=None):  # noqa: ARG001 - launcher keywords
        calls.append({"args": args, "env": env, "stdin": stdin})
        assert Path(args[2]).is_file()
        assert "PlaidExplorer1" in Path(args[2]).read_text()
        return local_process

    monkeypatch.setattr(
        paraview_plugin,
        "get_ParaView_plugin_path_one_file",
        lambda _path: tmp_path,
    )
    monkeypatch.setattr(paraview_plugin.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("PARAVIEW_EXEC", "custom-paraview")
    # The address inherited from the shell is the one of another server.
    monkeypatch.setenv("PLAID_HOST", "other.example")

    process = paraview_plugin.run_paraview_with_plugin_client_server(port=8123)

    assert process is local_process
    assert calls[0]["args"][:2] == ["custom-paraview", "--script"]
    assert calls[0]["env"]["SCRIPT_PATH"] == calls[0]["args"][2]
    assert calls[0]["stdin"] == paraview_plugin.subprocess.DEVNULL
    assert calls[0]["env"]["PV_PLUGIN_PATH"] == str(tmp_path)
    assert calls[0]["env"]["PLAID_PORT"] == "8123"
    assert calls[0]["env"]["PLAID_HOST"] == "127.0.0.1"
    assert os.environ["PARAVIEW_EXEC"] == "custom-paraview"


@pytest.mark.skipif(sys.platform == "win32", reason="WSL runs Linux Python")
@pytest.mark.parametrize(
    ("executable", "converted"),
    [
        ("/mnt/c/ParaView/bin/paraview.exe", True),
        ("paraview.exe", True),
        ("ParaView.EXE", True),
        ("/mnt/data/ParaView/bin/paraview", False),
    ],
)
def test_run_paraview_with_plugin_sets_wslenv_for_windows_paraview(
    monkeypatch,
    tmp_path,
    local_process,
    executable,
    converted,
):
    """WSL launches should propagate plugin variables to Windows ParaView."""
    calls = []

    monkeypatch.setattr(
        paraview_plugin,
        "get_ParaView_plugin_path_one_file",
        lambda _path: tmp_path,
    )
    monkeypatch.setattr(
        paraview_plugin.subprocess,
        "Popen",
        lambda args, env, stdin, process_group: (  # noqa: ARG005 - launcher keywords
            calls.append({"args": args, "env": env, "stdin": stdin}) or local_process
        ),
    )
    monkeypatch.setattr(
        paraview_plugin, "convert_wsl_to_win", lambda path: f"WIN{path}"
    )
    monkeypatch.setenv("PARAVIEW_EXEC", executable)

    monkeypatch.setenv("WSLENV", "EXISTING/u")
    paraview_plugin.run_paraview_with_plugin_client_server(port=8123)

    assert calls[0]["env"]["WSLENV"] == (
        "EXISTING/u:PV_PLUGIN_PATH/p:PARAVIEW_LOG_PLUGIN_VERBOSITY:PLAID_HOST:PLAID_PORT:SCRIPT_PATH"
    )
    assert calls[0]["env"]["PLAID_PORT"] == "8123"
    # A Windows ParaView started from a Windows drive cannot find a Linux path.
    script = calls[0]["args"][2]
    assert script.startswith("WIN") is converted
    assert calls[0]["env"]["SCRIPT_PATH"] == script


def test_paraview_script_uses_custom_tree_name(monkeypatch, tmp_path, local_process):
    """The options are reflected in the script passed to ParaView."""
    monkeypatch.setattr(
        paraview_plugin, "get_ParaView_plugin_path_one_file", lambda _path: tmp_path
    )
    scripts = []

    def fake_popen(args, env, stdin, process_group=None):  # noqa: ARG001 - launcher keywords
        assert env["SCRIPT_PATH"] == args[2]
        assert stdin == paraview_plugin.subprocess.DEVNULL
        scripts.append(Path(args[2]).read_text())
        return local_process

    monkeypatch.setattr(paraview_plugin.subprocess, "Popen", fake_popen)
    paraview_plugin.run_paraview_with_plugin_client_server(
        options={"tree_name": "A 'special' sample"}
    )
    assert "registrationName=\"A 'special' sample\"" in scripts[0]


def test_paraview_script_directory_is_cleaned_up_on_launch_failure(
    monkeypatch, tmp_path
):
    """A failed executable launch does not leave the generated script behind."""
    monkeypatch.setattr(
        paraview_plugin, "get_ParaView_plugin_path_one_file", lambda _path: tmp_path
    )
    script_paths = []

    def fail(args, env, stdin, process_group=None):  # noqa: ARG001 - launcher keywords
        assert env["SCRIPT_PATH"] == args[2]
        assert stdin == paraview_plugin.subprocess.DEVNULL
        script_paths.append(Path(args[2]))
        raise OSError("ParaView unavailable")

    monkeypatch.setattr(paraview_plugin.subprocess, "Popen", fail)
    with pytest.raises(OSError, match="ParaView unavailable"):
        paraview_plugin.run_paraview_with_plugin_client_server()
    assert not script_paths[0].exists()


def test_run_paraview_leaves_no_temporary_files(monkeypatch, tmp_path, local_process):
    """The script and the plugin are removed by the registered exit handler."""
    cleanups = []
    launched = []

    def fake_popen(args, env, stdin, process_group):  # noqa: ARG001 - launcher keywords
        launched.append(args)
        plugin_dir = Path(env["PV_PLUGIN_PATH"])
        assert [p.name for p in plugin_dir.iterdir()] == ["PlaidParaViewPlugin.py"]
        return local_process

    monkeypatch.setattr(paraview_plugin.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(paraview_plugin.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(paraview_plugin.atexit, "register", cleanups.append)

    paraview_plugin.run_paraview_with_plugin_client_server()
    assert launched
    for cleanup in cleanups:
        cleanup()

    assert list(tmp_path.iterdir()) == []


def test_process_operation_is_text_input_and_invalidates_cache_on_change():
    """Process operations accept arbitrary text and only clear changed data."""
    plugin_path = paraview_plugin.get_ParaView_plugin_path() / "PlaidParaViewPlugin.py"
    tree = ast.parse(plugin_path.read_text())
    process_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PlaidProcess"
    )
    method = next(
        node
        for node in process_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "SetProcessOperation"
    )
    assert len(method.decorator_list) == 1
    decorator = method.decorator_list[0]
    assert isinstance(decorator, ast.Call)
    assert isinstance(decorator.func, ast.Attribute)
    assert decorator.func.attr == "stringvector"
    assert {
        keyword.arg: ast.literal_eval(keyword.value) for keyword in decorator.keywords
    } == {"name": "ProcessOperation", "default_values": ""}

    method.decorator_list = []
    namespace = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(plugin_path), "exec"),
        namespace,
    )
    cache_clears = []
    client = SimpleNamespace(
        process_op="predict", _CleanCache=lambda: cache_clears.append(True)
    )
    namespace["SetProcessOperation"](client, "predict")
    assert cache_clears == []

    namespace["SetProcessOperation"](client, "custom_operation")
    assert client.process_op == "custom_operation"
    assert cache_clears == [True]


def test_process_request_json_returns_response_and_propagates_errors(
    monkeypatch, capsys
):
    """The process request returns JSON or raises the original transport error."""
    plugin_path = paraview_plugin.get_ParaView_plugin_path() / (
        "PlaidParaViewPlugin.py"
    )
    tree = ast.parse(plugin_path.read_text())
    process_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PlaidProcess"
    )
    method = next(
        node
        for node in process_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_request_json"
    )
    namespace = {
        "Any": Any,
        "Optional": Optional,
        "json": json,
        "request": request,
        "error": error,
        "socket": socket,
        "use_server_message": lambda _exc: None,
    }
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(plugin_path), "exec"),
        namespace,
    )
    client = SimpleNamespace(host="localhost", port_nb=8001)

    class Response:
        """Provide a JSON HTTP response context manager."""

        def __enter__(self):
            """Return the response."""
            return self

        def __exit__(self, *_args):
            """Close the response context."""

        def read(self):
            """Return a JSON-encoded process result."""
            return b'{"samples": []}'

    monkeypatch.setattr(request, "urlopen", lambda *_args, **_kwargs: Response())
    assert namespace["_request_json"](client, "/process", {}) == {"samples": []}

    failures = (
        (error.HTTPError("/process", 503, "Unavailable", {}, None), "HTTP error: 503"),
        (error.URLError(ConnectionRefusedError()), "Connection refused"),
        (TimeoutError(), "Connection timed out"),
    )
    for failure, message in failures:

        def fail(*_args, failure=failure, **_kwargs):
            raise failure

        monkeypatch.setattr(request, "urlopen", fail)
        with pytest.raises(type(failure)) as raised:
            namespace["_request_json"](client, "/process", {})
        assert raised.value is failure
        assert message in capsys.readouterr().out


def test_plugin_import_without_paraview_names_the_missing_module():
    """Outside ParaView, the import error must name what is missing."""
    if importlib.util.find_spec("paraview"):
        pytest.skip("needs a Python without ParaView")
    with pytest.raises(ModuleNotFoundError, match="paraview"):
        importlib.import_module("plaid.cli.paraview_plugin.PlaidParaViewPlugin")
