"""Public API for plaid.storage."""

from importlib import import_module
from types import ModuleType

from .callbacks import SampleCallback, SampleCallbackContext
from .common.reader import (
    load_infos_from_disk,
    load_infos_from_hub,
    load_problem_definitions_from_disk,
    load_problem_definitions_from_hub,
)
from .common.writer import (
    push_local_problem_definitions_to_hub,
    save_problem_definitions_to_disk,
)
from .reader import (
    download_from_hub,
    init_from_disk,
    init_streaming_from_hub,
)
from .registry import get_backend
from .writer import (
    push_to_hub,
    save_to_disk,
)

__all__ = [
    "download_from_hub",
    "init_from_disk",
    "init_streaming_from_hub",
    "push_to_hub",
    "save_to_disk",
    "load_problem_definitions_from_disk",
    "load_problem_definitions_from_hub",
    "load_infos_from_disk",
    "load_infos_from_hub",
    "push_local_problem_definitions_to_hub",
    "save_problem_definitions_to_disk",
    "get_backend",
    "SampleCallback",
    "SampleCallbackContext",
]


def __getattr__(name: str) -> ModuleType:
    """Load a backend package on first access, as ``plaid.storage.zarr``."""
    if name in ("cgns", "hf_datasets", "zarr"):
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
