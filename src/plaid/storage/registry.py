"""Backend registry for plaid.storage.

This module centralizes backend wiring so reader/writer code can use a single
source of truth for backend capabilities.
"""

from importlib import import_module
from typing import Any

from .backend_api import BackendModule

# Class names are replaced by the classes on first use: importing every backend
# would double the import time of plaid.
BACKENDS: dict[str, Any] = {
    "cgns": "CgnsBackend",
    "hf_datasets": "HFBackend",
    "zarr": "ZarrBackend",
}


def get_backend(name: str) -> BackendModule:
    """Return the backend object implementing the storage protocol.

    Backends expose static methods, so their classes satisfy the protocol
    directly. Avoid ``type[BackendModule]``: its runtime subclass check is
    unsupported for protocols with data members such as ``name``.

    Args:
        name: Registered storage backend name.

    Returns:
        The backend class exposing the storage methods and backend name.

    Raises:
        ValueError: If the backend name is not registered.
    """
    if name not in BACKENDS:
        raise ValueError(
            f"Error! backend '{name}' not available, option are: {list(BACKENDS.keys())}"
        )
    backend = BACKENDS[name]
    if isinstance(backend, str):
        backend = getattr(import_module(f".{name}", __package__), backend)
        BACKENDS[name] = backend
    return backend


def available_backends() -> list[str]:
    """Return available backend names in stable order."""
    return list(BACKENDS.keys())
