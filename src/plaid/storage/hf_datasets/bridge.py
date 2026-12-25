"""HF Datasets bridge utilities.

This module provides bridge functions for converting between PLAID datasets/samples
and Hugging Face Datasets format. It includes utilities for feature type conversion,
dataset generation from PLAID objects, and sample reconstruction.
"""

import os
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetDict, Features, Sequence, Value
from multiprocess.process import BaseProcess, parent_process

from plaid.storage.common.bridge import _apply_indexer, _as_integer_indexer
from plaid.storage.common.preprocessor import (
    build_sample_dict,
    exit_with_parent,
    select_stored_features,
)

from ...containers.sample import Sample

_initialized_pids: set[int] = set()  # processes in which ``_initialize_worker`` ran


def convert_dtype_to_hf_feature(feature_type: dict[str, Any]) -> Any:
    """Convert a PLAID feature type dict to Hugging Face Feature.

    Args:
        feature_type (dict): Dictionary with 'dtype' and 'ndim' keys.

    Returns:
        Any: The corresponding HF feature type (``Features`` or ``Sequence``).
    """
    base_dtype = feature_type["dtype"]
    ndim = feature_type["ndim"]

    feature = Value(base_dtype)
    for _ in range(ndim):
        feature = Sequence(feature)
    return feature


def convert_to_hf_feature(variable_schema: dict[str, dict]) -> Features:
    """Convert a PLAID variable schema to Hugging Face Features.

    Args:
        variable_schema (dict[str, dict]): Mapping of variable names to type dicts.

    Returns:
        Features: The HF Features object.

    Raises:
        ValueError: If a variable is an array of characters, which Arrow cannot store.
    """
    for path, feature_type in variable_schema.items():
        if feature_type["dtype"] == "S1":
            raise ValueError(
                f"Feature '{path}' is a {feature_type['ndim']}D array of bytes that "
                "varies between samples, which hf_datasets does not support: use the "
                "'zarr' or 'cgns' backend"
            )
    return Features(
        {k: convert_dtype_to_hf_feature(v) for k, v in variable_schema.items()}
    )


def _initialize_worker(
    worker_initializer: Callable[[], None],
) -> None:  # pragma: no cover (run in worker processes, not measured)
    """Call ``worker_initializer`` once per process, which may run several jobs."""
    if os.getpid() not in _initialized_pids:
        worker_initializer()
        _initialized_pids.add(os.getpid())


def _run_with_parent(
    target: Callable[..., None], *args: Any, **kwargs: Any
) -> None:  # pragma: no cover (run in worker processes, not measured)
    """Run the target of a process, which exits if its parent dies."""
    exit_with_parent(parent_process())
    target(*args, **kwargs)


@contextmanager
def tie_processes_to_parent() -> Iterator[None]:
    """Make the processes started by ``datasets`` exit if the current one is killed.

    ``datasets`` creates a pool and a manager, and gives no access to their
    initializers: the start of a process is replaced instead.
    """
    start = BaseProcess.start

    def start_tied(self: Any) -> None:
        self._target = partial(_run_with_parent, self._target)
        start(self)

    BaseProcess.start = start_tied
    try:
        yield
    finally:
        BaseProcess.start = start


def generator_to_datasetdict(
    generators: dict[str, Callable[..., Generator[Sample, None, None]]],
    variable_schema: dict,
    cache_dir: str,
    gen_kwargs: dict[str, dict[str, Any]] | None = None,
    processes_number: int = 1,
    writer_batch_size: int = 1,
    worker_initializer: Callable[[], None] | None = None,
) -> DatasetDict:
    """Convert PLAID dataset generators into a Hugging Face `datasets.DatasetDict`.

    This function takes generator functions that yield PLAID samples and converts them
    into a Hugging Face DatasetDict. Each generator corresponds to a split (e.g., "train",
    "test") and the function processes samples by flattening their structure and converting
    them to the Hugging Face format based on the provided variable schema.

    Args:
        generators (dict[str, Callable[..., Generator[Sample, None, None]]]):
            Mapping from split names (e.g., "train", "test") to generator functions.
            Each generator function must yield PLAID Sample objects that will be
            converted to the Hugging Face format.
        variable_schema (dict[str, dict]):
            Dictionary defining the schema of variables/features in the dataset.
            Maps feature names to their type information (dtype and ndim).
        cache_dir (str):
            Directory path used as cache directory for the Hugging Face
            dataset generation process.
        gen_kwargs (dict[str, dict[str, IndexArrayType]], optional):
            Optional mapping from split names to dictionaries of keyword arguments
            to be passed to each generator function. Useful for passing split-specific
            parameters like sample indices. Default is None, which creates empty
            kwargs for each split.
        processes_number (int, optional):
            Number of parallel processes to use when materializing the dataset from
            the generators. Default is 1 (no parallelization).
        writer_batch_size (int, optional):
            Batch size used when writing samples to disk in Hugging Face format.
            Default is 1.
        worker_initializer (callable, optional):
            Callable executed once in each worker process, before its first sample. It
            is not called when the samples are generated in the current process.

    Returns:
        datasets.DatasetDict:
            A Hugging Face DatasetDict containing one Dataset per split, where each
            dataset contains the samples generated by the corresponding generator.

    Example:
        >>> def train_generator():
        ...     for sample in train_samples:
        ...         yield sample
        >>> def test_generator():
        ...     for sample in test_samples:
        ...         yield sample
        >>> variable_schema = {
        ...     "velocity_x": {"dtype": "float32", "ndim": 2},
        ...     "velocity_y": {"dtype": "float32", "ndim": 2}
        ... }
        >>> ds_dict = generator_to_datasetdict(
        ...     generators={"train": train_generator, "test": test_generator},
        ...     variable_schema=variable_schema,
        ...     cache_dir="/tmp/hf_cache",
        ...     processes_number=4,
        ...     writer_batch_size=10
        ... )
        >>> print(ds_dict)
        DatasetDict({
            train: Dataset({
                features: ['velocity_x', 'velocity_y'],
                num_rows: ...
            }),
            test: Dataset({
                features: ['velocity_x', 'velocity_y'],
                num_rows: ...
            })
        })
    """
    hf_features = convert_to_hf_feature(variable_schema)

    all_features_keys = list(variable_schema.keys())
    main_pid = os.getpid()

    def generator_fn(gen_func, all_features_keys, **kwargs):
        # `datasets` creates the workers and gives no access to their initializer.
        if worker_initializer is not None and os.getpid() != main_pid:
            _initialize_worker(worker_initializer)  # pragma: no cover (same)
        for sample in gen_func(**kwargs):
            hf_sample, _, _ = build_sample_dict(sample)
            row = select_stored_features(sample, hf_sample, all_features_keys)
            for path, value in row.items():
                # Nested lists cannot hold the sizes that follow an empty dimension.
                if value is not None and 0 in value.shape[:-1]:
                    raise ValueError(
                        f"Feature '{path}' has shape {value.shape}: hf_datasets only "
                        "supports empty arrays along the last dimension"
                    )
            yield row

    _dict = {}
    for split_name, gen_func in generators.items():
        gen = partial(generator_fn, all_features_keys=all_features_keys)
        gen_kwargs_ = gen_kwargs or {split_name: {} for split_name in generators}
        with tie_processes_to_parent():
            _dict[split_name] = datasets.Dataset.from_generator(
                generator=gen,
                gen_kwargs={"gen_func": gen_func, **gen_kwargs_[split_name]},
                features=hf_features,
                cache_dir=cache_dir,
                num_proc=processes_number,
                writer_batch_size=writer_batch_size,
                split=datasets.splits.NamedSplit(split_name),
            )
    return DatasetDict(_dict)


def to_var_sample_dict(
    ds: Dataset,
    i: int,
    features: list[str] | None = None,
    indexers: dict[str, Any] | None = None,
) -> dict[str, np.ndarray | None]:
    """Convert a Hugging Face dataset row to a variable sample dict containing the features that vary in the dataset.

    Args:
        ds (datasets.Dataset): The Hugging Face dataset.
        i (int): The row index.
        features: Iterable of feature names (keys) to extract from the dataset.
        indexers: Optional mapping ``feature_path -> indexer`` used to select
            feature values along the last axis.

    Returns:
        dict[str, Optional[np.ndarray]]: The variable sample dictionary.
    """
    table = ds.data
    if ds._indices is not None:  # the rows of ``select``, ``shuffle``, ``filter``...
        i = ds._indices.column(0)[i].as_py()

    if features is None:
        selected_features = list(table.column_names)
    else:
        missing = set(features) - set(table.column_names)
        if missing:  # pragma: no cover
            raise KeyError(f"Missing features in hf_dataset: {sorted(missing)}")
        selected_features = features

    var_sample_dict = {}
    indexers = indexers or {}

    for name in selected_features:
        if isinstance(table[name][i], pa.NullScalar):
            var_sample_dict[name] = None  # pragma: no cover
        else:
            value = table[name][i].values
            if value is None:
                var_sample_dict[name] = None  # pragma: no cover
            else:
                if name in indexers:
                    var_sample_dict[name] = _extract_indexed_arrow(
                        value, indexers[name], name
                    )
                elif isinstance(value, pa.ListArray):
                    var_sample_dict[name] = _to_numpy_arrow(value)
                elif isinstance(value, pa.StringArray):  # pragma: no cover
                    var_sample_dict[name] = value.to_numpy(zero_copy_only=False)
                else:
                    var_sample_dict[name] = value.to_numpy(zero_copy_only=True)

    return var_sample_dict


def _extract_indexed_arrow(value: Any, indexer: Any, feat_name: str) -> np.ndarray:
    """Extract selected indices along the last axis from an Arrow value."""
    if indexer is None:  # pragma: no cover
        return _to_numpy_arrow(value)

    if isinstance(indexer, slice):
        return _apply_indexer(_to_numpy_arrow(value), indexer, feat_name)

    idx = _as_integer_indexer(indexer, feat_name)

    # Best effort: for primitive arrays, gather directly with Arrow before numpy conversion.
    if isinstance(value, pa.Array) and not isinstance(value, pa.ListArray):
        axis_size = len(value)
        if np.any(idx >= axis_size) or np.any(idx < -axis_size):
            raise IndexError(
                f"Indexer for feature '{feat_name}' contains out-of-bounds values "
                f"for last axis of size {axis_size}"
            )
        idx_arrow = pa.array(idx % axis_size, type=pa.int64())  # no negatives
        taken = value.take(idx_arrow)
        return taken.to_numpy(zero_copy_only=False)

    return _apply_indexer(_to_numpy_arrow(value), idx, feat_name)


def _to_numpy_arrow(value: Any) -> np.ndarray:
    """Convert Arrow values used by storage bridge to numpy arrays."""
    if isinstance(value, pa.ListArray):
        shape = []
        while isinstance(value, pa.ListArray):
            shape.append(len(value) // int(np.prod(shape)))
            value = value.flatten()
        flat = value.to_numpy(zero_copy_only=False)
        return flat.reshape(*shape, -1).copy()
    if isinstance(value, pa.StringArray):  # pragma: no cover
        return value.to_numpy(zero_copy_only=False)
    return value.to_numpy(zero_copy_only=False)


def sample_to_var_sample_dict(
    hf_sample: dict[str, Any],
) -> dict[str, Any]:
    """Convert a Hugging Face sample dict to variable sample dict.

    Args:
        hf_sample (dict): The HF sample dictionary.

    Returns:
        dict: The processed variable sample dictionary.
    """
    var_sample_dict = {}
    for name, value in hf_sample.items():
        if value is None:
            var_sample_dict[name] = None
        else:
            var_sample_dict[name] = np.array(value)
    return var_sample_dict
