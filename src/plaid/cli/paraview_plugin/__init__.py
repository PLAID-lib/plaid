"""Utilities to launch ParaView with the PLAID plugin configured."""

import atexit
import os
import selectors
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import IO, Optional, Protocol, cast, runtime_checkable

paraview_exec = "paraview"
_WINDOWS_LAUNCH_TIMEOUT = 10.0
_WINDOWS_STOP_TIMEOUT = 10.0


@runtime_checkable
class _PipeStream(Protocol):
    """Text pipe exposing the operations used by the launcher."""

    def read(self) -> str:
        """Read the remaining text from the pipe."""
        ...

    def readline(self) -> str:
        """Read the next line from the pipe."""
        ...

    def close(self) -> None:
        """Close the pipe."""
        ...


@runtime_checkable
class _PowerShellLauncher(Protocol):
    """PowerShell waiter used to launch and watch Windows ParaView."""

    stdout: IO[str] | None
    stderr: IO[str] | None

    @property
    def returncode(self) -> int | None:
        """Return the waiter exit code once it has exited."""
        ...

    def poll(self) -> int | None:
        """Return the waiter exit code without waiting."""
        ...

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the waiter to exit."""
        ...

    def kill(self) -> None:
        """Force the waiter to stop."""
        ...


@runtime_checkable
class _LauncherHandle(Protocol):
    """Minimal launcher handle needed to expose its exit code."""

    @property
    def returncode(self) -> int | None:
        """Return the launcher exit code once it has exited."""
        ...


@runtime_checkable
class ParaViewProcess(Protocol):
    """Process interface shared by ``subprocess.Popen`` and Windows wrappers."""

    pid: int

    @property
    def returncode(self) -> int | None:
        """Return the process exit code once it has exited."""
        ...

    def poll(self) -> int | None:
        """Return the process exit code without waiting."""
        ...

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the process to exit and return its exit code."""
        ...

    def terminate(self) -> None:
        """Ask the process to stop."""
        ...

    def kill(self) -> None:
        """Force the process to stop."""
        ...


def get_ParaView_plugin_path():
    """Returns the path to the ParaView plugin directory."""
    return Path(__file__).parent


def get_ParaView_plugin_path_one_file(path: Path | str | None = None) -> str:
    """Returns the path to a temporary directory containing the plugin as a single file.

    all the helper module are included in the plugin file to make it self contained and
    avoid the need of copying multiple file in the temporary directory.
    """
    plugin_path = Path(__file__).parent / "PlaidParaViewPlugin.py"
    with open(plugin_path) as f:
        plugin_content = f.read()

    import plaid.utils.cgns_json as cgns_json

    with open(Path(cgns_json.__file__)) as f:
        sample_json_content = f.read()

    import plaid.utils.json_codec as json_codec

    with open(Path(json_codec.__file__)) as f:
        json_codec_content = f.read()

    import plaid.utils.cgns_vtk as cgns_vtk

    with open(Path(cgns_vtk.__file__)) as f:
        cgns_vtk_content = f.read()

    plugin_content = plugin_content.replace(
        "# ##INCLUDE PLACEHOLDER##",
        json_codec_content + sample_json_content + cgns_vtk_content,
    )
    plugin_content = plugin_content.replace("from __future__ import annotations", "")

    plugin_content = plugin_content.replace(
        "from .json_codec import decode_leaf_value, encode_leaf_value", ""
    )

    if path is not None:
        tmpdir = Path(path)
    else:
        tmpdir = tempfile.mkdtemp()

    directory = Path(tmpdir)
    file_path = os.path.join(directory, "PlaidParaViewPlugin.py")

    # Write full plugin to the temporary file
    with open(file_path, "w") as f:
        f.write(plugin_content)
    return str(tmpdir)


def convert_wsl_to_win(wsl_path: str) -> str:
    r"""Converts a WSL path to Windows."""
    result = subprocess.run(
        ["wslpath", "-w", wsl_path], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _quote_windows_argument(argument: str) -> str:
    """Quote one argument for the Windows command-line parser."""
    if argument and not any(char in argument for char in ' \t\n"'):
        return argument
    quoted = ['"']
    backslashes = 0
    for char in argument:
        if char == "\\":
            backslashes += 1
        elif char == '"':
            quoted.append("\\" * (2 * backslashes + 1) + '"')
            backslashes = 0
        else:
            quoted.append("\\" * backslashes + char)
            backslashes = 0
    quoted.append("\\" * (2 * backslashes) + '"')
    return "".join(quoted)


def _powershell_string(value: str) -> str:
    """Quote a literal string for a PowerShell command."""
    return "'" + value.replace("'", "''") + "'"


def _to_windows_path(path: str) -> str:
    """Convert an absolute WSL path, leaving Windows names untouched."""
    return convert_wsl_to_win(path) if path.startswith("/") else path


def _read_line_with_timeout(stream: _PipeStream, timeout: float) -> str:
    """Read one line from a pipe without waiting indefinitely."""
    fileno = getattr(stream, "fileno", None)
    if fileno is None or os.name == "nt":
        return _read_line_in_thread(stream, timeout)
    try:
        fd = fileno()
    except (OSError, ValueError):
        # In-memory streams used by tests have no file descriptor.
        return _read_line_in_thread(stream, timeout)
    selector = selectors.DefaultSelector()
    chunks: list[bytes] = []
    deadline = time.monotonic() + timeout
    try:
        try:
            selector.register(fd, selectors.EVENT_READ)
        except (OSError, ValueError):
            return _read_line_in_thread(stream, timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise TimeoutError("Timed out while reading PowerShell output")
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            newline_index = chunk.find(b"\n")
            if newline_index != -1:
                chunks.append(chunk[: newline_index + 1])
                break
            chunks.append(chunk)
    finally:
        selector.close()
    encoding = getattr(stream, "encoding", None) or "utf-8"
    return b"".join(chunks).decode(encoding, errors="replace")


def _read_line_in_thread(stream: _PipeStream, timeout: float) -> str:
    """Read one line in a daemon thread to bound blocking streams."""
    result: list[str] = []
    errors: list[BaseException] = []

    def read() -> None:
        try:
            result.append(stream.readline())
        except (OSError, ValueError) as exc:
            errors.append(exc)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout)
    if reader.is_alive():
        raise TimeoutError("Timed out while reading PowerShell output")
    if errors:
        raise errors[0]
    return result[0] if result else ""


def _stop_launcher(launcher: _PowerShellLauncher) -> None:
    """Kill the PowerShell waiter if it has not exited yet."""
    if launcher.poll() is None:
        launcher.kill()
        launcher.wait()


def _read_launcher_stderr(launcher: _PowerShellLauncher) -> str:
    """Read the waiter error output once it has stopped."""
    return launcher.stderr.read() if launcher.stderr is not None else ""


def _close_launcher_pipes(launcher: _PowerShellLauncher) -> None:
    """Close waiter pipes so later output cannot fill or leak them."""
    for stream in (launcher.stdout, launcher.stderr):
        if stream is not None:
            stream.close()


class _WindowsParaViewProcess:
    """Process wrapper that stops the Windows process started by PLAID.

    Args:
        launcher: PowerShell process waiting for the Windows ParaView.
        pid: Windows process identifier returned by ``Start-Process``.
        start_token: Windows creation time, used to reject a reused PID.
    """

    uses_process_group = False

    def __init__(self, launcher: _LauncherHandle, pid: int, start_token: str) -> None:
        self._launcher = cast(_PowerShellLauncher, launcher)
        self.pid = pid
        self._start_token = start_token

    @property
    def returncode(self) -> int | None:
        """Exit code of the PowerShell waiter, once it has exited."""
        return self._launcher.returncode

    def poll(self) -> int | None:
        """Return the waiter status without blocking."""
        return self._launcher.poll()

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the Windows ParaView process through its waiter.

        Args:
            timeout: Maximum number of seconds to wait.

        Returns:
            The ParaView exit code.
        """
        return self._launcher.wait(timeout=timeout)

    def terminate(self) -> None:
        """Stop the launched Windows process without touching reused PIDs."""
        self._stop_windows_process(force=False)

    def kill(self) -> None:
        """Force the launched Windows process to stop."""
        self._stop_windows_process(force=True)

    def _stop_windows_process(self, force: bool) -> None:
        """Stop only the Windows process whose PID and creation time match."""
        force_option = " -Force" if force else ""
        script = (
            "$ErrorActionPreference = 'SilentlyContinue'; "
            f"$p = Get-Process -Id {self.pid} -ErrorAction SilentlyContinue; "
            f"if ($null -ne $p -and $p.StartTime.ToFileTimeUtc() -eq "
            f"{int(self._start_token)}) {{ "
            f"Stop-Process -InputObject $p{force_option} "
            "-ErrorAction SilentlyContinue }"
        )
        try:
            subprocess.run(
                [
                    "powershell.exe",
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    script,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=_WINDOWS_STOP_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            pass


def _start_windows_paraview(
    executable: str,
    arguments: list[str],
    env: dict[str, str],
    process_group: int | None,
) -> _WindowsParaViewProcess:
    """Start a Windows ParaView from WSL and return its real Windows PID.

    Args:
        executable: ParaView executable, as a WSL or Windows path.
        arguments: Command-line arguments passed to ParaView.
        env: Environment exposed to the Windows process through ``WSLENV``.
        process_group: Process group of the PowerShell waiter.

    Returns:
        A process wrapper using the Windows PID and creation time.

    Raises:
        OSError: If PowerShell cannot start ParaView or report its PID.
    """
    windows_exe = _to_windows_path(executable)
    command_line = " ".join(_quote_windows_argument(arg) for arg in arguments)
    script = (
        "$ErrorActionPreference = 'Stop'; "
        f"$p = Start-Process -FilePath {_powershell_string(windows_exe)} "
        f"-ArgumentList {_powershell_string(command_line)} -PassThru; "
        '[Console]::Out.WriteLine("$($p.Id) $($p.StartTime.ToFileTimeUtc())"); '
        "[Console]::Out.Flush(); "
        "$p.WaitForExit(); "
        "exit $p.ExitCode"
    )
    launcher = subprocess.Popen(
        [
            "powershell.exe",
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        process_group=process_group,
    )
    try:
        line = ""
        try:
            if launcher.stdout is not None:
                line = _read_line_with_timeout(launcher.stdout, _WINDOWS_LAUNCH_TIMEOUT)
        except TimeoutError as exc:
            _stop_launcher(launcher)
            stderr = _read_launcher_stderr(launcher)
            raise OSError(
                "Timed out waiting for PowerShell to report the Windows "
                f"ParaView PID: {stderr.strip()}"
            ) from exc
        pid_text, _, start_token = line.strip().partition(" ")
        if not line or not pid_text.isdigit() or not start_token.isdigit():
            _stop_launcher(launcher)
            stderr = _read_launcher_stderr(launcher)
            raise OSError(
                f"Cannot start Windows ParaView with PowerShell: {stderr.strip()}"
            )
    except BaseException:
        _stop_launcher(launcher)
        raise
    finally:
        _close_launcher_pipes(launcher)
    return _WindowsParaViewProcess(launcher, int(pid_text), start_token)


def run_paraview_with_plugin_client_server(
    port: int = 8000,
    options: dict[str, str] | None = None,
    host: str = "127.0.0.1",
    process_group: int | None = None,
) -> ParaViewProcess:
    """Launch ParaView with the plugin and a generated explorer script.

    Args:
        port: Port of the PLAID data API.
        options: Optional source settings, including ``tree_name``.
        host: Address at which the plugin reaches the PLAID data API.
        process_group: Process group of ParaView, see ``subprocess.Popen``.

    Returns:
        The ParaView process.
    """
    my_env = os.environ.copy()

    # A killed process leaves this directory: the next viewer removes it by its name.
    script_dir = tempfile.TemporaryDirectory(prefix=f"plaid-viewer-{os.getpid()}-")
    try:
        # Separate from the script, because ParaView may load every file in this path.
        plugin_dir = Path(script_dir.name) / "plugin"
        plugin_dir.mkdir()
        my_env["PV_PLUGIN_PATH"] = str(get_ParaView_plugin_path_one_file(plugin_dir))
        # my_env["PARAVIEW_LOG_PLUGIN_VERBOSITY"] = "ON" # uncomment this for debug
        my_env["PLAID_HOST"] = host
        my_env["PLAID_PORT"] = str(port)

        current_pv_path = os.environ.get("PARAVIEW_EXEC", paraview_exec)
        windows_exec = os.name != "nt" and current_pv_path.lower().endswith(".exe")
        if windows_exec or current_pv_path.startswith("/mnt/"):
            my_env["WSLENV"] = (
                (my_env.get("WSLENV", "") + ":" if my_env.get("WSLENV") else "")
                + "PV_PLUGIN_PATH/p:PARAVIEW_LOG_PLUGIN_VERBOSITY:PLAID_HOST:PLAID_PORT:SCRIPT_PATH"
            )

        if options is None:
            options = {}
        tree_name = options.get("tree_name", "PlaidExplorer1")

        script = f"""

#### import the simple module from the paraview
from paraview.simple import *
#### disable automatic camera reset on 'Show'
paraview.simple._DisableFirstRenderCameraReset()

# create a new 'Plaid Explorer'
plaidExplorer1 = PlaidExplorer(registrationName={tree_name!r})
plaidExplorer1.UpdatePipeline()
# get animation scene
animationScene1 = GetAnimationScene()

# update animation scene based on data timesteps
animationScene1.UpdateAnimationUsingDataTimeSteps()

# get active view
renderView1 = GetActiveViewOrCreate('RenderView')
# show data in view
plaidExplorer1Display = Show(plaidExplorer1, renderView1)

# trace defaults for the display properties.
plaidExplorer1Display.Representation = 'Surface'

# reset view to fit data
renderView1.ResetCamera(False, 0.9)

# update the view to ensure updated data information
renderView1.Update()
Show(plaidExplorer1)
Render()
Show(plaidExplorer1)
Render()
"""
        file_path = os.path.join(script_dir.name, "script.py")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(script)
        if windows_exec:
            # Windows would look for a Linux path on the drive of the working directory.
            file_path = convert_wsl_to_win(file_path)
        my_env["SCRIPT_PATH"] = file_path
        if windows_exec:
            process = _start_windows_paraview(
                current_pv_path,
                ["--script", file_path],
                my_env,
                process_group,
            )
        else:
            process = subprocess.Popen(
                [current_pv_path, "--script", file_path],
                env=my_env,
                stdin=subprocess.DEVNULL,
                process_group=process_group,
            )
    except BaseException:
        script_dir.cleanup()
        raise
    # ParaView may not read the files immediately after Popen returns.
    atexit.register(script_dir.cleanup)
    return process
