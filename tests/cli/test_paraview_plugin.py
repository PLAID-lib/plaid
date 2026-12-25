"""Tests for the ParaView plugin CLI helper module."""

import ast
import importlib.util
import io
import json
import os
import socket
import subprocess
import sys
import threading
import warnings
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


def test_windows_paraview_arguments_quote_spaces_and_quotes():
    """Windows command-line quoting preserves paths and quoted arguments."""
    assert (
        paraview_plugin._quote_windows_argument(
            r"Z:\Program Files\ParaView\bin\paraview.exe"
        )
        == r'"Z:\Program Files\ParaView\bin\paraview.exe"'
    )
    assert (
        paraview_plugin._quote_windows_argument("Z:\\Program Files\\")
        == r'"Z:\Program Files\\"'
    )
    assert paraview_plugin._quote_windows_argument("--script") == "--script"
    assert paraview_plugin._quote_windows_argument('a"b') == r'"a\"b"'
    assert paraview_plugin._quote_windows_argument(r"a\"b") == r'"a\\\"b"'


class _FakePipeStream:
    """In-memory pipe stream implementing the launcher stream protocol."""

    def __init__(self, readline):
        self._readline = readline

    def read(self) -> str:
        """Read the remaining text."""
        return ""

    def readline(self) -> str:
        """Read the next line from the configured callback."""
        return self._readline()

    def close(self) -> None:
        """Close the stream."""


def test_read_line_with_timeout_reads_stream_without_fileno():
    """An in-memory stream without fileno is read in a worker thread."""
    stream = _FakePipeStream(lambda: "memory line\n")

    assert paraview_plugin._read_line_with_timeout(stream, 1.0) == "memory line\n"


def test_read_line_with_timeout_falls_back_when_selector_rejects_fd():
    """A stream whose descriptor cannot be polled is read in a thread."""

    class InvalidDescriptorStream(_FakePipeStream):
        """Report an invalid descriptor while still providing text lines."""

        def fileno(self) -> int:
            return -1

    stream = InvalidDescriptorStream(lambda: "fallback line\n")

    assert paraview_plugin._read_line_with_timeout(stream, 1.0) == "fallback line\n"


@pytest.mark.skipif(sys.platform == "win32", reason="WSL launches read POSIX pipes")
def test_read_line_with_timeout_reads_until_eof_without_newline():
    """A final line without newline is assembled across pipe reads."""

    class PipeStream(_FakePipeStream):
        """Expose a real pipe descriptor to the selector."""

        def __init__(self, fd):
            super().__init__(lambda: "")
            self._fd = fd

        def fileno(self) -> int:
            return self._fd

    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"partial")
        os.close(write_fd)
        write_fd = -1
        stream = PipeStream(read_fd)
        assert paraview_plugin._read_line_with_timeout(stream, 1.0) == "partial"
    finally:
        if write_fd != -1:
            os.close(write_fd)
        os.close(read_fd)


@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_read_line_with_timeout_propagates_thread_read_error(error_type):
    """Errors raised by a background reader are re-raised to the caller."""

    def fail() -> str:
        raise error_type("broken pipe")

    with pytest.raises(error_type, match="broken pipe"):
        paraview_plugin._read_line_with_timeout(_FakePipeStream(fail), 1.0)


def test_read_line_with_timeout_raises_when_reader_blocks():
    """A stream that blocks longer than the timeout raises TimeoutError."""
    release = threading.Event()

    class BlockingStream(_FakePipeStream):
        """Block until the test releases the background reader."""

        def readline(self) -> str:
            release.wait(timeout=5)
            return "too late\n"

    try:
        with pytest.raises(TimeoutError, match="Timed out"):
            paraview_plugin._read_line_with_timeout(BlockingStream(None), 0.01)
    finally:
        release.set()


def test_windows_paraview_process_poll_delegates_to_launcher():
    """Polling the wrapper reports the PowerShell waiter status."""
    launcher = SimpleNamespace(returncode=7, poll=lambda: 7)
    process = paraview_plugin._WindowsParaViewProcess(launcher, 4242, "123456789")

    assert process.poll() == 7


@pytest.mark.skipif(sys.platform == "win32", reason="WSL runs Linux Python")
def test_wsl_windows_paraview_uses_real_windows_pid(monkeypatch, tmp_path):
    """WSL launches return the Windows PID and preserve plugin arguments."""
    captured = {}

    class Waiter:
        """PowerShell waiter reporting the Windows process identity."""

        stdout = io.StringIO("777 123456789\n")
        stderr = io.StringIO("")
        returncode = None

        @staticmethod
        def poll():
            return None

        @staticmethod
        def wait(timeout=None):  # noqa: ARG004 - process interface
            return 3

        @staticmethod
        def kill():
            raise AssertionError("the waiter must not be killed")

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return Waiter()

    monkeypatch.setattr(
        paraview_plugin, "get_ParaView_plugin_path_one_file", lambda _path: tmp_path
    )
    monkeypatch.setattr(paraview_plugin.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        paraview_plugin,
        "convert_wsl_to_win",
        lambda path: (
            r"Z:\Program Files\ParaView\bin\paraview.exe"
            if path.endswith("paraview.exe")
            else r"Z:\Temp Folder\script.py"
        ),
    )
    monkeypatch.setenv(
        "PARAVIEW_EXEC", "/mnt/c/Program Files/ParaView/bin/paraview.exe"
    )

    process = paraview_plugin.run_paraview_with_plugin_client_server(
        port=8123, process_group=0
    )

    assert process.pid == 777
    assert process.wait(timeout=1) == 3
    assert process.returncode is None
    assert Waiter.stdout.closed
    assert Waiter.stderr.closed
    assert captured["kwargs"]["process_group"] == 0
    script = captured["args"][-1]
    assert (
        "$p = Start-Process -FilePath 'Z:\\Program Files\\ParaView\\bin\\paraview.exe'"
        in script
    )
    assert "-ArgumentList '--script \"Z:\\Temp Folder\\script.py\"' -PassThru" in script
    assert "$p.WaitForExit()" in script


def test_windows_paraview_stop_checks_pid_identity(monkeypatch):
    """Stopping verifies the Windows start time before using Stop-Process."""
    runs = []

    def fake_run(args, **kwargs):
        runs.append((args, kwargs))
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(paraview_plugin.subprocess, "run", fake_run)
    process = paraview_plugin._WindowsParaViewProcess(
        SimpleNamespace(returncode=None), 4242, "123456789"
    )

    process.terminate()
    args, kwargs = runs[0]
    script = args[-1]
    assert "Get-Process -Id 4242" in script
    assert "$p.StartTime.ToFileTimeUtc() -eq 123456789" in script
    assert "Stop-Process -InputObject $p -ErrorAction SilentlyContinue" in script
    assert "Stop-Process -Id" not in script
    assert "-Force" not in script
    assert kwargs["timeout"] == paraview_plugin._WINDOWS_STOP_TIMEOUT

    process.kill()
    args, kwargs = runs[1]
    script = args[-1]
    assert "$p.StartTime.ToFileTimeUtc() -eq 123456789" in script
    assert "Stop-Process -InputObject $p -Force -ErrorAction SilentlyContinue" in script
    assert kwargs["timeout"] == paraview_plugin._WINDOWS_STOP_TIMEOUT


def test_windows_paraview_stop_ignores_subprocess_timeout(monkeypatch):
    """A stuck PowerShell stop command does not crash process cleanup."""

    def fake_run(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(paraview_plugin.subprocess, "run", fake_run)
    process = paraview_plugin._WindowsParaViewProcess(
        SimpleNamespace(returncode=None), 4242, "123456789"
    )

    process.terminate()
    process.kill()


def test_windows_paraview_launch_timeout_kills_launcher(monkeypatch):
    """A PowerShell waiter that never prints a PID is stopped at timeout."""
    launcher = Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        monkeypatch.setattr(
            paraview_plugin.subprocess, "Popen", lambda *_args, **_kwargs: launcher
        )
        monkeypatch.setattr(paraview_plugin, "_WINDOWS_LAUNCH_TIMEOUT", 0.1)
        with pytest.raises(OSError, match="Timed out"):
            paraview_plugin._start_windows_paraview("paraview.exe", [], {}, None)
        assert launcher.poll() is not None
        assert launcher.stdout is not None and launcher.stdout.closed
        assert launcher.stderr is not None and launcher.stderr.closed
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait()
        if launcher.stdout is not None:
            launcher.stdout.close()
        if launcher.stderr is not None:
            launcher.stderr.close()


def test_windows_paraview_launch_closes_pipes_without_resource_warning(monkeypatch):
    """PID discovery closes the waiter pipes once the identity is read."""
    launcher = Popen(
        [
            sys.executable,
            "-u",
            "-c",
            'import time; print("777 123456789", flush=True); time.sleep(60)',
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        monkeypatch.setattr(
            paraview_plugin.subprocess, "Popen", lambda *_args, **_kwargs: launcher
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            process = paraview_plugin._start_windows_paraview(
                "paraview.exe", [], {}, None
            )
            assert process.pid == 777
            assert launcher.stdout is not None and launcher.stdout.closed
            assert launcher.stderr is not None and launcher.stderr.closed
            assert not [
                warning
                for warning in caught
                if issubclass(warning.category, ResourceWarning)
            ]
    finally:
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait()
        if launcher.stdout is not None:
            launcher.stdout.close()
        if launcher.stderr is not None:
            launcher.stderr.close()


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
        ("/mnt/d/ParaView/bin/paraview", False),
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

    class Waiter:
        """PowerShell waiter reporting a Windows PID and creation time."""

        stdout = io.StringIO("4242 123456789\n")
        stderr = io.StringIO("")
        returncode = None

        @staticmethod
        def poll():
            return None

        @staticmethod
        def wait(timeout=None):  # noqa: ARG004 - process interface
            return 0

        @staticmethod
        def kill():
            pass

    def fake_popen(args, env, stdin, **kwargs):
        calls.append({"args": args, "env": env, "stdin": stdin, **kwargs})
        return Waiter() if converted else local_process

    monkeypatch.setattr(
        paraview_plugin,
        "get_ParaView_plugin_path_one_file",
        lambda _path: tmp_path,
    )
    monkeypatch.setattr(paraview_plugin.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        paraview_plugin, "convert_wsl_to_win", lambda path: f"WIN{path}"
    )
    monkeypatch.setenv("PARAVIEW_EXEC", executable)

    monkeypatch.setenv("WSLENV", "EXISTING/u")
    process = paraview_plugin.run_paraview_with_plugin_client_server(port=8123)

    assert calls[0]["env"]["WSLENV"] == (
        "EXISTING/u:PV_PLUGIN_PATH/p:PARAVIEW_LOG_PLUGIN_VERBOSITY:PLAID_HOST:PLAID_PORT:SCRIPT_PATH"
    )
    assert calls[0]["env"]["PLAID_PORT"] == "8123"
    script = calls[0]["env"]["SCRIPT_PATH"]
    if converted:
        # A Windows ParaView is started through PowerShell to obtain its Windows PID.
        assert script.startswith("WIN")
        assert process.pid == 4242
        assert calls[0]["args"][:2] == ["powershell.exe", "-NoLogo"]
        assert "Start-Process" in calls[0]["args"][-1]
        assert "-PassThru" in calls[0]["args"][-1]
        assert script in calls[0]["args"][-1]
    else:
        # Other launches keep the direct executable and argument list.
        assert calls[0]["args"][:2] == [executable, "--script"]
        assert calls[0]["args"][2] == script
        assert process is local_process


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


def test_paraview_script_directory_is_cleaned_up_on_plugin_failure(
    monkeypatch, tmp_path
):
    """Plugin setup failure removes the temporary script directory."""
    monkeypatch.setattr(paraview_plugin.tempfile, "tempdir", str(tmp_path))

    def fail(_path):
        raise OSError("plugin unavailable")

    monkeypatch.setattr(paraview_plugin, "get_ParaView_plugin_path_one_file", fail)
    with pytest.raises(OSError, match="plugin unavailable"):
        paraview_plugin.run_paraview_with_plugin_client_server()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="WSL runs Linux Python")
def test_paraview_script_directory_is_cleaned_up_on_windows_launch_failure(
    monkeypatch, tmp_path
):
    """A failed PowerShell launch removes the temporary script directory."""
    monkeypatch.setattr(paraview_plugin.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(
        paraview_plugin, "get_ParaView_plugin_path_one_file", lambda _path: tmp_path
    )
    monkeypatch.setenv("PARAVIEW_EXEC", "/mnt/c/ParaView/bin/paraview.exe")
    monkeypatch.setattr(
        paraview_plugin, "convert_wsl_to_win", lambda path: f"WIN{path}"
    )

    class FailingWaiter:
        """PowerShell waiter reporting an error without a PID."""

        stdout = io.StringIO("")
        stderr = io.StringIO("PowerShell failure")
        returncode = 1

        @staticmethod
        def poll():
            return 1

        @staticmethod
        def wait(timeout=None):  # noqa: ARG004 - process interface
            return 1

        @staticmethod
        def kill():
            raise AssertionError("an exited waiter must not be killed")

    monkeypatch.setattr(
        paraview_plugin.subprocess,
        "Popen",
        lambda *_args, **_kwargs: FailingWaiter(),
    )
    with pytest.raises(OSError, match="PowerShell failure"):
        paraview_plugin.run_paraview_with_plugin_client_server()
    assert list(tmp_path.iterdir()) == []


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
