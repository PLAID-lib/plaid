"""Serve PLAID datasets over a small HTTP API.

The ``plaid-serve`` command exposes local PLAID datasets to client tools and
the ParaView plugin. It supports lightweight discovery routes (``GET /health``
and ``GET /entry_points``) plus JSON ``POST`` routes for dataset metadata,
problem definitions, and samples.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Container, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from email.message import Message
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast, runtime_checkable
from urllib.parse import urlparse

from plaid.containers import Sample
from plaid.storage import init_from_disk
from plaid.storage.common.reader import (
    load_infos_from_disk,
    load_problem_definitions_from_disk,
)
from plaid.utils.sample_json import sample_to_json_payload

log = logging.getLogger(__name__)
_T = TypeVar("_T")

HEALTH_PAYLOAD: dict[str, object] = {"status": "ok"}
ENTRY_POINTS_PAYLOAD: dict[str, object] = {
    "process": False,
    "problem_definition": True,
    "infos": True,
    "samples": True,
}
POST_DATASET_ROUTES = {"/samples", "/problem_definition", "/infos"}
PROCESS_UNSUPPORTED_PAYLOAD: dict[str, object] = {
    "error": "Endpoint /process is not supported by PLAID serve"
}
MAX_REQUEST_BYTES = 1024 * 1024
MAX_DISCARDED_BYTES = 100 * MAX_REQUEST_BYTES
WRITE_CHUNK_BYTES = 64 * 1024
MAX_SAMPLE_IDS = 100
MAX_READS = 5
STOP_TIMEOUT = 5
# Same message for every cause, so that clients cannot probe the file system.
DATASET_UNAVAILABLE = "Dataset is not available"


@runtime_checkable
class ServeContextProtocol(Protocol):
    """Interface required by the HTTP request handler."""

    def resolve_dataset_uri(self, request: dict[str, object]) -> str:
        """Resolve a dataset URI from a request payload."""
        ...

    def get_sample_objects(
        self,
        dataset_uri: str,
        split: str | None,
        sample_ids: list[int],
    ) -> list[Sample]:
        """Return samples selected by the request."""
        ...

    def get_infos(self, dataset_uri: str) -> dict[str, object]:
        """Return dataset infos as a JSON-serializable dictionary."""
        ...

    def get_problem_definition(
        self, dataset_uri: str, name: str | None = None
    ) -> dict[str, object]:
        """Return one problem definition as a JSON-serializable dictionary."""
        ...


@runtime_checkable
class ServerLifecycleProtocol(Protocol):
    """Interface required by the server/process lifecycle helper."""

    def serve_forever(self) -> None:
        """Serve requests until shutdown."""

    def shutdown(self) -> None:
        """Stop serving requests."""

    def server_close(self) -> None:
        """Close the server socket."""


def _content_length(headers: Message) -> int:
    """Return the size of a request body.

    Args:
        headers: Request headers.

    Returns:
        Number of bytes, 0 without a body.

    Raises:
        ValueError: If the size is not declared, or is not a valid number.
    """
    if "Transfer-Encoding" in headers:
        raise ValueError(
            "Transfer-Encoding is not supported: send the body with Content-Length"
        )
    value = headers.get("Content-Length", "0").strip()
    # int() refuses very long numbers.
    if not (value.isascii() and value.isdecimal() and len(value) < 20):
        raise ValueError("Content-Length must be a valid number of bytes")
    return int(value)


def _parse_optional_request_payload(
    handler: BaseHTTPRequestHandler,
) -> dict[str, object]:
    """Parse an optional JSON request payload from an HTTP handler.

    Args:
        handler: Request handler exposing headers and input stream.

    Returns:
        Parsed JSON object, or an empty dictionary when no body is provided.

    Raises:
        ValueError: If a provided body is invalid, too large or not a JSON object.
    """
    content_length = _content_length(handler.headers)
    if content_length == 0:
        return {}
    if content_length > MAX_REQUEST_BYTES:
        raise ValueError(f"Request body must not exceed {MAX_REQUEST_BYTES} bytes")

    raw = handler.rfile.read(content_length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except RecursionError as exc:
        raise ValueError("Request body is nested too deeply") from exc
    if not isinstance(payload, dict):  # pragma: no cover
        raise ValueError("Request body must be a JSON object")
    return cast(dict[str, object], payload)


def _parse_dataset_uri(request: dict[str, object]) -> str:
    """Extract dataset location from a request payload.

    Supported keys are ``dataset`` and ``uri``.

    Args:
        request: Parsed JSON payload.

    Returns:
        Dataset location string.

    Raises:
        ValueError: If no valid dataset location is provided.
    """
    for key in ("dataset", "uri"):
        value = request.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("dataset path/URI is required (dataset or uri)")


def _resolve_dataset_uri(
    request: dict[str, object],
    default_dataset_uri: str | None,
    dataset_root: str | None = None,
) -> str:
    """Resolve an authorized dataset path from request payload or server default.

    Args:
        request: Parsed JSON payload.
        default_dataset_uri: Optional dataset configured at server start. When
            set, it is the only dataset that can be requested.
        dataset_root: Optional directory containing the datasets that can be
            requested. Relative requests are resolved against it.

    Returns:
        Resolved dataset path.

    Raises:
        ValueError: If no dataset can be resolved or the dataset is not authorized.
    """
    default = (default_dataset_uri or "").strip()
    try:
        requested = _parse_dataset_uri(request)
    except ValueError:
        if default:
            return str(Path(default).resolve())
        raise

    try:
        path = Path(dataset_root or "", requested).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(DATASET_UNAVAILABLE) from exc

    if default:
        authorized = path == Path(default).resolve()
    else:
        authorized = bool(dataset_root) and path.is_relative_to(
            Path(dataset_root).resolve()
        )
    if not authorized:
        raise ValueError(DATASET_UNAVAILABLE)
    return str(path)


@contextmanager
def _hide_load_errors(dataset_uri: str) -> Iterator[None]:
    """Log dataset loading errors and report a neutral one to the client.

    Args:
        dataset_uri: Dataset path being loaded.

    Yields:
        Nothing.

    Raises:
        ValueError: If the dataset cannot be loaded.
    """
    try:
        yield
    except Exception as exc:
        log.warning("Failed to load dataset from %s", dataset_uri, exc_info=True)
        raise ValueError(DATASET_UNAVAILABLE) from exc


def _dataset_version(dataset_uri: str) -> tuple[int, int, int] | None:
    """Identify the version of a dataset, without reading it.

    Args:
        dataset_uri: Dataset path.

    Returns:
        Signature of ``infos.yaml``, which is written last, or ``None`` without this file.
    """
    try:
        stat = Path(dataset_uri, "infos.yaml").stat()
    except (OSError, ValueError):  # ValueError: NUL character in the path
        return None
    return stat.st_mtime_ns, stat.st_ino, stat.st_size


def _read_one_version(dataset_uri: str, read: Callable[[], _T]) -> _T:
    """Read a dataset, again if it was replaced meanwhile.

    Args:
        dataset_uri: Dataset path.
        read: Function reading the files.

    Returns:
        Result of ``read``, whose data all come from one version of the dataset.

    Raises:
        ValueError: If the dataset is replaced during every attempt.
    """
    for _ in range(MAX_READS):
        version = _dataset_version(dataset_uri)
        try:
            result = read()
        except Exception:
            if _dataset_version(dataset_uri) == version:
                raise
        else:
            if _dataset_version(dataset_uri) == version:
                return result
    raise ValueError(DATASET_UNAVAILABLE)


def _parse_split(request: dict[str, object]) -> str | None:
    """Extract optional split from request payload.

    Args:
        request: Parsed JSON payload.

    Returns:
        The split name if provided, else ``None``.

    Raises:
        ValueError: If split is present but invalid.
    """
    split = request.get("split")
    if split is None:
        return None
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string")
    return split.strip()


def _validate_sample_request(
    request: dict[str, object],
) -> list[int]:
    """Validate and extract common sample request fields.

    Args:
        request: Parsed JSON payload.

    Returns:
        Requested sample identifiers.

    Raises:
        ValueError: If request fields are invalid.
    """
    sample_ids = request.get("sample_ids")

    if not isinstance(sample_ids, list) or not all(
        isinstance(sample_id, int) for sample_id in sample_ids
    ):
        raise ValueError("sample_ids must be a list of integers")
    if len(sample_ids) == 0:
        raise ValueError("sample_ids must not be empty")
    if len(sample_ids) > MAX_SAMPLE_IDS:
        raise ValueError(
            f"sample_ids must contain at most {MAX_SAMPLE_IDS} values; "
            "send several requests to get more samples"
        )
    if len(set(sample_ids)) < len(sample_ids):
        raise ValueError("sample_ids must not contain duplicates")
    if any(sample_id < 0 for sample_id in sample_ids):
        raise ValueError("sample_ids must be non-negative integers")

    return sample_ids


def _is_allowed_host(host: str, allowed_hosts: set[str]) -> bool:
    """Check the ``Host`` header of a request.

    Args:
        host: Header value, with or without a port.
        allowed_hosts: Accepted names, in lower case.

    Returns:
        Whether the host is an IP address or an accepted name.
    """
    match = re.fullmatch(r"(?:\[([^\[\]]+)\]|([^:\[\]]+))(?::[0-9]*)?", host.strip())
    if match is None:
        return False
    name = match[1] or match[2]
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return name.lower() in allowed_hosts
    return True


def _is_allowed_request(
    hosts: Sequence[str],
    origin: str | None,
    allowed_hosts: set[str],
    allowed_origins: Container[str | None] = (),
) -> bool:
    """Check the ``Host`` and ``Origin`` headers of a request.

    Args:
        hosts: Values of the ``Host`` headers.
        origin: Value of the ``Origin`` header, in which browsers name the page that
            sends the request.
        allowed_hosts: Accepted host names, in lower case.
        allowed_origins: Names, in lower case, of the pages accepted when their
            address differs from the host.

    Returns:
        Whether the request has one accepted host, and comes from a page of the
        server or not from a page.
    """
    if len(hosts) != 1 or not _is_allowed_host(hosts[0], allowed_hosts):
        return False
    if origin is None:
        return True
    try:
        page = urlparse(origin)
    except ValueError:
        return False
    return page.netloc == hosts[0] or page.hostname in allowed_origins


@dataclass(slots=True)
class _DatasetStore:
    """Cached dataset/converter dictionaries for a dataset URI."""

    datasetdict: dict[str, Any]
    converterdict: dict[str, Any]
    version: tuple[int, int, int] | None = None


@dataclass(slots=True)
class ServeContext:
    """Serving context shared by all HTTP handlers."""

    default_dataset_uri: str | None = None
    stores: dict[str, _DatasetStore] = field(default_factory=dict)
    dataset_root: str | None = None

    def resolve_dataset_uri(self, request: dict[str, object]) -> str:
        """Resolve dataset URI from a request or the server default.

        Args:
            request: Parsed JSON payload.

        Returns:
            Resolved path of an authorized dataset.
        """
        return _resolve_dataset_uri(
            request, self.default_dataset_uri, self.dataset_root
        )

    def _get_store(self, dataset_uri: str) -> _DatasetStore:
        """Load a PLAID dataset from disk, or get it from the cache if it is unchanged.

        Args:
            dataset_uri: Path returned by ``resolve_dataset_uri``.

        Returns:
            Loaded/cached dataset store.

        Raises:
            ValueError: If dataset cannot be loaded.
        """
        version = _dataset_version(dataset_uri)
        store = self.stores.get(dataset_uri)
        if store is not None and store.version == version:
            return store

        with _hide_load_errors(dataset_uri):
            datasetdict, converterdict = init_from_disk(dataset_uri)

        if len(datasetdict) == 0:
            raise ValueError("Dataset has no splits")

        store = _DatasetStore(datasetdict, converterdict, version)
        self.stores[dataset_uri] = store
        return store

    @staticmethod
    def _resolve_split(store: _DatasetStore, split: str | None) -> str:
        """Resolve a split key from request.

        Args:
            store: Dataset store.
            split: Requested split, or ``None``.

        Returns:
            Resolved split key.

        Raises:
            ValueError: If split is ambiguous or unknown.
        """
        available = list(store.datasetdict.keys())
        if split is not None:
            if split not in store.datasetdict:
                raise ValueError(
                    f"Unknown split {split!r}; available splits: {sorted(available)}"
                )
            return split

        if len(available) == 1:
            return available[0]

        raise ValueError(
            "split is required when dataset has multiple splits; "
            f"available splits: {sorted(available)}"
        )

    def get_sample_objects(
        self,
        dataset_uri: str,
        split: str | None,
        sample_ids: list[int],
    ) -> list[Sample]:
        """Return source samples from a PLAID dataset.

        Args:
            dataset_uri: Dataset path/URI.
            split: Requested split.
            sample_ids: Existing sample IDs.

        Returns:
            PLAID sample objects.

        Raises:
            ValueError: If the split or a sample ID is unknown.
        """
        return _read_one_version(
            dataset_uri, lambda: self._read_samples(dataset_uri, split, sample_ids)
        )

    def _read_samples(
        self, dataset_uri: str, split: str | None, sample_ids: list[int]
    ) -> list[Sample]:
        """Read samples, see ``get_sample_objects``."""
        store = self._get_store(dataset_uri)
        split_key = self._resolve_split(store, split)
        dataset = store.datasetdict[split_key]
        converter = store.converterdict[split_key]

        # zarr and CGNS datasets are keyed by ID, Hugging Face ones by position.
        available_ids = getattr(dataset, "ids", range(len(dataset)))
        unknown_ids = [i for i in sample_ids if i not in available_ids]
        if unknown_ids:
            raise ValueError(
                f"Unknown sample_ids for split {split_key!r}: {unknown_ids}"
            )

        return [converter.to_plaid(dataset, sample_id) for sample_id in sample_ids]

    @staticmethod
    def get_infos(dataset_uri: str) -> dict[str, object]:
        """Return dataset infos as a JSON-serializable dictionary.

        Args:
            dataset_uri: Dataset path/URI.

        Returns:
            Serialized dataset infos.
        """
        with _hide_load_errors(dataset_uri):
            infos = _read_one_version(
                dataset_uri, lambda: load_infos_from_disk(dataset_uri)
            )
        return cast(dict[str, object], infos.model_dump())

    @staticmethod
    def get_problem_definition(
        dataset_uri: str,
        name: str | None = None,
    ) -> dict[str, object]:
        """Return one problem definition JSON.

        Args:
            dataset_uri: Dataset path/URI.
            name: Optional problem definition name to select.

        Returns:
            Serialized problem definition.

        Raises:
            ValueError: If the requested definition is unavailable.
        """
        with _hide_load_errors(dataset_uri):
            problem_definitions = _read_one_version(
                dataset_uri, lambda: load_problem_definitions_from_disk(dataset_uri)
            )
        if not problem_definitions:
            raise ValueError("Dataset has no problem definition")
        if name is not None:
            if name not in problem_definitions:
                raise ValueError(
                    f"Problem definition {name!r} not found; available definitions: "
                    f"{sorted(problem_definitions)}"
                )
            return cast(dict[str, object], problem_definitions[name].model_dump())

        if "PLAID_benchmark" in problem_definitions:
            return cast(
                dict[str, object],
                problem_definitions["PLAID_benchmark"].model_dump(),
            )
        if len(problem_definitions) == 1:
            problem_definition = next(iter(problem_definitions.values()))
            return cast(dict[str, object], problem_definition.model_dump())

        first_name = sorted(problem_definitions)[0]
        return cast(dict[str, object], problem_definitions[first_name].model_dump())


class _Handler(BaseHTTPRequestHandler):
    """HTTP handler for PLAID dataset requests."""

    # Seconds without any progress of a read or write before closing the connection.
    timeout = 30

    def parse_request(self) -> bool:
        """Parse and check the request line and headers, for every route and method.

        Returns:
            Whether the request can be handled.
        """
        if not super().parse_request():
            return False

        server = cast("_ServeHTTPServer", self.server)
        if _is_allowed_request(
            self.headers.get_all("Host", []),
            self.headers.get("Origin"),
            server.allowed_hosts,
        ):
            try:
                _content_length(self.headers)
                urlparse(self.path)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return False
            return True

        # An unread body can reset the connection before the client reads the reply.
        with suppress(ValueError):
            _parse_optional_request_payload(self)
        self._send_json(
            {
                "error": "Host is not allowed; use an IP address, localhost, "
                "or a name declared with --allowed-host. "
                "Pages of other sites cannot send requests"
            },
            status=HTTPStatus.FORBIDDEN,
        )
        return False

    def _send_json(
        self,
        payload: dict[str, object],
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # The time limit covers a whole write: small ones only stop stalled clients.
        for start in range(0, len(body), WRITE_CHUNK_BYTES):
            self.wfile.write(body[start : start + WRITE_CHUNK_BYTES])
        self._discard_large_body()

    def _discard_large_body(self) -> None:
        """Read a body refused for its size, so that the client can read the reply.

        Closing a connection with unread data resets it, and the reply is lost.
        """
        try:
            length = _content_length(self.headers)
        except ValueError:  # unknown size: read until the client leaves
            length = MAX_DISCARDED_BYTES
        if length <= MAX_REQUEST_BYTES:
            return
        remaining = min(length, MAX_DISCARDED_BYTES)
        with suppress(ConnectionError):  # the client can leave after the reply
            while remaining > 0 and (data := self.rfile.read1(WRITE_CHUNK_BYTES)):
                remaining -= len(data)

    def do_GET(self) -> None:
        """Handle GET serve API discovery requests."""
        parsed = urlparse(self.path)

        if parsed.path == "/health":
            self._send_json(HEALTH_PAYLOAD)
            return

        if parsed.path == "/entry_points":
            self._send_json(ENTRY_POINTS_PAYLOAD)
            return

        self._send_json({"GET error": "Not Found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        """Handle POST serve API requests."""
        parsed = urlparse(self.path)

        if parsed.path not in POST_DATASET_ROUTES:
            # An unread body can reset the connection before the client reads the reply.
            with suppress(ValueError):
                _parse_optional_request_payload(self)

        if parsed.path == "/health":
            self._send_json(HEALTH_PAYLOAD)
            return

        if parsed.path == "/process":
            self._send_json(
                PROCESS_UNSUPPORTED_PAYLOAD,
                status=HTTPStatus.NOT_IMPLEMENTED,
            )
            return

        if parsed.path not in POST_DATASET_ROUTES:
            self._send_json({"POST error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            request_payload = _parse_optional_request_payload(self)
            server = cast("_ServeHTTPServer", self.server)
            dataset_uri = server.context.resolve_dataset_uri(request_payload)

            if parsed.path == "/problem_definition":
                problem_definition_name = request_payload.get(
                    "problem_definition",
                    request_payload.get("problem_definition_name"),
                )
                if problem_definition_name is not None and not isinstance(
                    problem_definition_name, str
                ):
                    raise ValueError("problem_definition must be a string")
                self._send_json(
                    server.context.get_problem_definition(
                        dataset_uri,
                        name=problem_definition_name,
                    )
                )
                return

            if parsed.path == "/infos":
                self._send_json(server.context.get_infos(dataset_uri))
                return

            sample_ids = _validate_sample_request(request_payload)
            split = _parse_split(request_payload)
            samples = server.context.get_sample_objects(
                dataset_uri=dataset_uri,
                split=split,
                sample_ids=sample_ids,
            )
            self._send_json(
                {"samples": [sample_to_json_payload(sample) for sample in samples]}
            )
            return

        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except TimeoutError:
            raise  # The base class logs it and closes the connection.
        except Exception:
            log.exception("Serve API request failed")
            self._send_json(
                {"error": "Internal server error"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )


class _ServeHTTPServer(ThreadingHTTPServer):
    """HTTP server holding shared serving context."""

    def __init__(
        self,
        server_address: tuple[str, int],
        context: ServeContextProtocol,
        allowed_hosts: Iterable[str] = (),
    ) -> None:
        super().__init__(server_address, _Handler)
        self.context = context
        self.allowed_hosts = {
            name.lower() for name in ("localhost", server_address[0], *allowed_hosts)
        }


def _build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="plaid-serve",
        description="Run PLAID dataset server for client/ParaView integrations.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port.")
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="NAME",
        help="Machine name, without port, that clients use to reach the server. "
        "Can be repeated. IP addresses, localhost and --host are always allowed.",
    )
    datasets = parser.add_mutually_exclusive_group(required=True)
    datasets.add_argument(
        "--dataset",
        default=None,
        help="Path of the only dataset served.",
    )
    datasets.add_argument(
        "--root",
        default=None,
        help="Directory containing the datasets that requests can select.",
    )
    parser.add_argument(
        "--ParaViewRun",
        action="store_true",
        help="Run ParaView before the server (path from the PARAVIEW_EXEC env variable).",
    )
    return parser


def _signal_group(process: Any, signum: int) -> bool:
    """Send a signal to a process and to those it started.

    Args:
        process: Leader of a process group. It can have exited before the others.
        signum: Signal to send, or 0 to only look for running processes.

    Returns:
        Whether the group exists. It never does on Windows, which has no groups.
    """
    if sys.platform == "win32" or getattr(process, "uses_process_group", True) is False:
        return False
    try:
        os.killpg(process.pid, signum)
    except OSError:  # no such group, or only zombies on macOS
        return False
    return True


def _kill_process(process: Any) -> None:
    """Kill an external process and those it started.

    Args:
        process: Process to kill.
    """
    if sys.platform == "win32" or not _signal_group(process, signal.SIGKILL):
        process.kill()


def _stop_process(process: Any) -> None:
    """Terminate an external process, and kill it if it does not exit in time.

    Args:
        process: Process to stop, with those it started.
    """
    if not _signal_group(process, signal.SIGTERM):
        process.terminate()
    deadline = time.monotonic() + STOP_TIMEOUT
    try:
        process.wait(timeout=STOP_TIMEOUT)
        # A launch script can exit before the ParaView it started.
        while _signal_group(process, 0):
            if time.monotonic() > deadline:
                raise subprocess.TimeoutExpired("ParaView", STOP_TIMEOUT)
            time.sleep(0.05)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        _kill_process(process)
        process.wait()


def _run_server_until_process_exits(
    server: ServerLifecycleProtocol,
    process: Any,
) -> int:
    """Run the HTTP server until an external process exits.

    Args:
        server: HTTP server to run in a background thread.
        process: External process whose lifetime controls the server.

    Returns:
        Exit code of the process, or 0 after a keyboard interrupt.
    """
    return_code = 0
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    try:
        log.info("Waiting for ParaView to stop")
        return_code = process.wait()
        if return_code:
            log.error("ParaView exited with code %s", return_code)
    except KeyboardInterrupt:
        log.info("Stopping ParaView after keyboard interrupt")
        _stop_process(process)
    except Exception:
        log.exception("Stopping ParaView after unexpected server lifecycle error")
        _kill_process(process)
        raise
    finally:
        log.info("Shutting down PLAID data API")
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)
    return return_code


def main(argv: list[str] | None = None) -> int:
    """Run HTTP server for PLAID dataset access.

    Args:
        argv: Optional override of ``sys.argv[1:]`` for tests.

    Returns:
        Process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.dataset is not None and not Path(args.dataset).is_dir():
        parser.error(f"--dataset directory does not exist: {args.dataset}")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Clean up on SIGTERM as on Ctrl-C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    context = ServeContext(default_dataset_uri=args.dataset, dataset_root=args.root)
    try:
        server = _ServeHTTPServer(
            (str(args.host), int(args.port)), context, args.allowed_host
        )
    except OSError as exc:
        log.error(
            "Cannot listen on %s:%s: %s", args.host, args.port, exc.strerror or exc
        )
        return 1
    log.info("PLAID data API listening on http://%s:%s", args.host, server.server_port)

    if not args.ParaViewRun:
        log.info("Running PLAID data API until interrupted")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            log.info("Shutting down PLAID data API")
        finally:
            server.server_close()
    else:
        from .paraview_plugin import run_paraview_with_plugin_client_server

        # ParaView has its own process group, which a closed terminal does not stop.
        if (
            sys.platform != "win32"
            and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN  # nohup
        ):
            signal.signal(signal.SIGHUP, signal.default_int_handler)
        address = str(server.server_address[0])
        try:
            process = run_paraview_with_plugin_client_server(
                port=server.server_port,
                host="127.0.0.1" if address == "0.0.0.0" else address,
                process_group=0,
            )
        except BaseException:
            server.server_close()
            raise
        log.info("Running PLAID data API for ParaView")
        return _run_server_until_process_exits(server, process)

    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
