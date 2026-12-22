"""Protocol definition for storage backend modules."""

from collections.abc import Callable, Generator, Iterable, Mapping
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    runtime_checkable,
)

import numpy as np

from .callbacks import SampleCallback

if TYPE_CHECKING:
    from datasets import IterableDataset

    from ..containers.sample import Sample
    from ..infos import Infos


@runtime_checkable
class BackendModule(Protocol):
    """Protocol describing required methods for storage backend plugins."""

    name: str

    @staticmethod
    def init_from_disk(path: str | Path) -> Mapping[str, Any]:
        """Load a dataset dictionary from local storage."""
        ...

    @staticmethod
    def download_from_hub(
        repo_id: str,
        local_dir: str | Path,
        split_ids: dict[str, Iterable[int]] | None = None,
        features: list[str] | None = None,  # noqa: ARG001
        overwrite: bool = False,
    ) -> Path:
        """Download a dataset dictionary from a remote hub into a local folder."""
        ...

    @staticmethod
    def init_datasetdict_streaming_from_hub(
        repo_id: str,
        split_ids: dict[str, Iterable[int]] | None = None,
        features: list[str] | None = None,  # noqa: ARG001
    ) -> dict[str, "IterableDataset"]:
        """Initialize a streaming dataset dictionary from a remote hub."""
        ...

    @staticmethod
    def generate_to_disk(
        output_folder: str | Path,
        generators: dict[str, Callable[..., Generator["Sample", None, None]]],
        variable_schema: dict[str, dict] | None = None,  # noqa: ARG001
        gen_kwargs: dict[str, dict[str, Any]] | None = None,
        num_proc: int = 1,
        verbose: bool = False,
        sample_callback: SampleCallback | None = None,
        worker_initializer: Callable[[], None] | None = None,
    ) -> None:
        """Generate and save a dataset dictionary to local storage.

        ``sample_callback`` is called after each CGNS sample is written.
        """
        ...

    @staticmethod
    def push_local_to_hub(
        repo_id: str, local_dir: str | Path, num_workers: int = 1
    ) -> None:
        """Push a local dataset dictionary to a remote hub repository."""
        ...

    @staticmethod
    def configure_dataset_card(
        repo_id: str,
        infos: "Infos",
        local_dir: str | Path | None = None,
        viewer: bool = False,
        pretty_name: str | None = None,
        dataset_long_description: str | None = None,
        illustration_urls: list[str] | None = None,
        arxiv_paper_urls: list[str] | None = None,
    ) -> None:  # pragma: no cover
        """Configure metadata for a dataset card associated with a repository."""
        ...

    @staticmethod
    def to_var_sample_dict(
        dataset: Any,
        idx: int,
        features: list[str] | None = None,
        indexers: dict[str, Any] | None = None,
    ) -> dict[str, np.ndarray | None]:
        """Convert a backend sample to PLAID variable-sample dictionary representation."""
        ...

    @staticmethod
    def sample_to_var_sample_dict(
        sample: dict[str, Any],
    ) -> dict[str, Any]:
        """Convert a backend-native sample object to a variable-sample dictionary."""
        ...
