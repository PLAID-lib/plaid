"""Zarr dataset writer module.

This module provides functionality for writing and managing datasets in Zarr format
for the PLAID library. It includes utilities for generating datasets from sample
generators, saving them to disk with optimized chunking and uploading to Hugging Face
Hub.

Key features:
- Parallel and sequential dataset generation from generators
- Automatic chunking for efficient storage
- Integration with Hugging Face Hub for dataset sharing
"""

from collections.abc import Callable, Generator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from huggingface_hub import HfApi

from plaid.storage.common.bridge import encode_strings, flatten_path
from plaid.storage.common.preprocessor import (
    build_sample_dict,
    select_stored_features,
)
from plaid.storage.common.writer import (
    configure_dataset_card,  # noqa: F401
    write_split,
)

from ...containers.sample import Sample


def _auto_chunks(shape: tuple[int, ...], target_n: int) -> tuple[int, ...]:
    """Computes automatic chunk sizes for Zarr arrays based on shape and target size.

    Args:
        shape (tuple[int, ...]): The shape of the array.
        target_n (int): The target number of elements per chunk.

    Returns:
        tuple[int, ...]: The computed chunk sizes.
    """
    # ensure pure Python ints
    target_n = int(target_n)
    shape = tuple(int(s) for s in shape)

    # elements in one "row"
    elems_per_slice = int(np.prod(shape[1:]) or 1)

    rows = max(1, target_n // elems_per_slice)
    rows = min(rows, shape[0])  # cannot exceed the dimension size

    # chunk sizes must be positive, even along an empty dimension
    return tuple(max(1, s) for s in (rows,) + shape[1:])


def write_sample(
    split_root: Any,
    sample: Sample,
    var_features_keys: list[str],
    sample_counter: int,
) -> None:
    """Write a single PLAID sample to a Zarr group on disk.

    This function serializes one ``Sample`` instance into a dedicated Zarr group
    under the given split root. Each sample is written as:

        sample_<zero-padded index>/

    Only variable features listed in ``var_features_keys`` are written. Feature
    paths are flattened before being used as Zarr array names.

    Behavior:
      - A new Zarr group named ``sample_{sample_counter:09d}`` is created.
      - Each selected feature is written as a Zarr array if its value is not ``None``.
      - NumPy arrays with Unicode dtype (``dtype.kind == 'U'``) are converted to
        NUL-separated ``uint8`` arrays to ensure stable storage (notably for Zarr v3).
      - Chunk sizes are automatically determined using ``_auto_chunks`` with a
        target chunk size of approximately 5 million elements.

    Args:
        split_root:
            Open Zarr group corresponding to a dataset split
            (e.g. ``zarr.open_group(..., mode="a")``).

        sample (Sample):
            PLAID ``Sample`` object to serialize.

        var_features_keys (list[str]):
            List of feature paths (as defined in the variable schema) to extract
            and write for this sample.

        sample_counter (int):
            Global index of the sample within the split, used to generate the
            group name and ensure deterministic ordering.

    Notes:
        - The function assumes ``split_root`` already exists and is writable.
        - No schema validation is performed at write time.
        - Missing features (``None`` values, and their times) are silently skipped.
        - The function is side-effect only and returns ``None``.

    Raises:
        zarr.errors.ContainsGroupError:
            If a sample group with the same name already exists.
        OSError / IOError:
            If an underlying filesystem or Zarr write error occurs.
    """
    sample_dict, _, _ = build_sample_dict(sample)
    sample_data = select_stored_features(sample, sample_dict, var_features_keys)

    g = split_root.create_group(f"sample_{sample_counter:09d}")
    for key, value in sample_data.items():
        if value is not None and (value.size or not key.endswith("_times")):
            if isinstance(value, np.ndarray) and value.dtype.kind == "U":
                # Unicode → bytes (stable Zarr V3)
                value = np.frombuffer(encode_strings(value), dtype=np.uint8)

            g.create_array(
                flatten_path(key),
                data=value,
                chunks=_auto_chunks(value.shape, 5_000_000),
            )


def generate_datasetdict_to_disk(
    output_folder: str | Path,
    generators: dict[str, Callable[..., Generator[Sample, None, None]]],
    variable_schema: dict[str, dict],
    gen_kwargs: dict[str, dict[str, Any]] | None = None,
    num_proc: int = 1,
    verbose: bool = False,
    worker_initializer: Callable[[], None] | None = None,
) -> None:
    """Generates and saves a dataset dictionary to disk in Zarr format.

    This function processes sample generators for different dataset splits,
    converts samples to dictionaries, and writes them to Zarr arrays on disk.
    It supports both sequential and parallel processing modes. In parallel mode,
    gen_kwargs must be provided with batch information for each split.

    Args:
        output_folder (Union[str, Path]): Base directory where the dataset will be saved.
            A 'data' subdirectory will be created inside this folder.
        generators (dict[str, Callable[..., Generator[Sample, None, None]]]):
            Dictionary mapping split names (e.g., "train", "test") to generator
            functions that yield Sample objects.
        variable_schema (dict[str, dict]): Schema describing the structure and types
            of variables/features in the samples.
        gen_kwargs (Optional[dict[str, dict[str, IndexArrayType]]]): Optional
            generator arguments for parallel processing. Must include "shards_ids"
            for each split when num_proc > 1. Required for parallel execution.
        num_proc (int, optional): Number of processes to use for parallel processing.
            Defaults to 1 (sequential). Must be > 1 only when gen_kwargs is provided.
        verbose (bool, optional): Whether to display progress bars during processing.
            Defaults to False.
        worker_initializer (callable, optional): Callable executed once when each
            worker process starts. It must be picklable when using the ``spawn``
            start method.

    Returns:
        None: This function does not return a value; it writes the dataset directly
            to disk.

    Raises:
        ValueError: If two features would be stored under the same Zarr key, or if
            ``num_proc > 1`` without "shards_ids".
    """
    var_features_keys = list(variable_schema.keys())
    stored = {}
    for path in var_features_keys:
        other = stored.setdefault(flatten_path(path), path)
        if other != path:
            raise ValueError(
                f"Features '{other}' and '{path}' share the same zarr key "
                f"'{flatten_path(path)}', please rename one of them"
            )

    output_folder = Path(output_folder) / "data"
    output_folder.mkdir(exist_ok=True, parents=True)

    gen_kwargs_ = gen_kwargs or {sn: {} for sn in generators}

    for split_name, gen_func in generators.items():
        split_root = zarr.open_group(  # create/overwrite
            str(output_folder / split_name), mode="w"
        )
        write_split(
            split_name,
            gen_func,
            partial(write_sample, split_root, var_features_keys=var_features_keys),
            gen_kwargs_.get(split_name, {}).get("shards_ids", []),
            num_proc=num_proc,
            verbose=verbose,
            worker_initializer=worker_initializer,
        )


def push_local_datasetdict_to_hub(
    repo_id: str, local_dir: str | Path, num_workers: int = 1
) -> None:  # pragma: no cover
    """Pushes a local dataset directory to Hugging Face Hub.

    This function uploads the contents of a local directory to a specified
    Hugging Face repository as a dataset. It uses the HfApi to handle large
    folder uploads with configurable parallelism.

    Args:
        repo_id (str): The Hugging Face repository ID where the dataset will be uploaded
            (e.g., "username/dataset_name").
        local_dir (str or Path): Path to the local directory containing the dataset files
            to upload.
        num_workers (int, optional): Number of worker threads to use for uploading.
            Defaults to 1.

    Returns:
        None: This function does not return a value; it uploads the dataset directly
            to Hugging Face Hub.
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
