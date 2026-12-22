"""CGNS dataset writer module.

This module provides functionality for writing datasets in CGNS format for the PLAID library.
It includes utilities for generating datasets from sample generators, saving to disk
and uploading to Hugging Face Hub.
"""

import logging
from collections.abc import Callable, Generator
from functools import partial
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from ...containers.sample import Sample
from ..callbacks import SampleCallback, SampleCallbackContext
from ..common.writer import (
    configure_dataset_card,  # noqa: F401
    write_split,
)

logger = logging.getLogger(__name__)


def _write_sample(
    split_path: Path,
    split_name: str,
    sample_callback: SampleCallback | None,
    sample: Sample,
    sample_counter: int,
) -> None:
    """Write one sample to disk, then call ``sample_callback`` if any."""
    sample_path = split_path / f"sample_{sample_counter:09d}"
    sample.save_to_dir(sample_path)

    if sample_callback is not None:
        sample_callback(
            SampleCallbackContext(sample, split_name, sample_counter, sample_path)
        )


def generate_datasetdict_to_disk(
    output_folder: str | Path,
    generators: dict[str, Callable[..., Generator[Sample, None, None]]],
    variable_schema: dict[str, dict] | None = None,  # noqa: ARG001
    gen_kwargs: dict[str, dict[str, Any]] | None = None,
    num_proc: int = 1,
    verbose: bool = False,
    sample_callback: SampleCallback | None = None,
    worker_initializer: Callable[[], None] | None = None,
) -> None:
    """Generates and saves a dataset to disk in CGNS format.

    Args:
        output_folder: Base directory to save the dataset.
        generators: Dict of split generators.
        variable_schema: Unused variable schema.
        gen_kwargs: Optional generator kwargs for parallel processing.
        num_proc: Number of processes.
        verbose: Whether to show progress.
        sample_callback: Optional callback invoked with the written sample and its
            context. In parallel mode, it must be picklable and process-safe.
        worker_initializer: Optional callable executed once when each worker
            process starts. It must be picklable when using the ``spawn`` start
            method.
    """
    output_folder = Path(output_folder)

    output_folder = output_folder / "data"
    output_folder.mkdir(exist_ok=True, parents=True)

    gen_kwargs_ = gen_kwargs or {sn: {} for sn in generators}

    for split_name, gen_func in generators.items():
        split_path = output_folder / split_name
        split_path.mkdir(exist_ok=True, parents=True)

        write_split(
            split_name,
            gen_func,
            partial(_write_sample, split_path, split_name, sample_callback),
            gen_kwargs_.get(split_name, {}).get("shards_ids", []),
            num_proc=num_proc,
            verbose=verbose,
            worker_initializer=worker_initializer,
        )


def push_local_datasetdict_to_hub(
    repo_id: str, local_dir: str | Path, num_workers: int = 1
) -> None:  # pragma: no cover
    """Pushes a local dataset directory to Hugging Face Hub.

    Args:
        repo_id: The repository ID.
        local_dir: Local directory path.
        num_workers: Number of upload workers.
    """
    api = HfApi()
    api.upload_large_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="dataset",
        num_workers=num_workers,
        ignore_patterns=["*.tmp"],
        allow_patterns=["data/*"],
    )
