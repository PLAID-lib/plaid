"""Zarr bridge utilities.

This module provides utility functions for bridging between PLAID samples and Zarr storage format.
It includes functions for key transformation and sample data conversion.
"""

import os
from typing import Any

import numpy as np
from zarr.storage import LocalStore

from plaid.storage.common.bridge import decode_strings, flatten_path


def to_var_sample_dict(
    zarr_dataset: Any,
    idx: int,
    features: list[str] | None,
    indexers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extracts a sample dictionary from a Zarr dataset by index.

    Args:
        zarr_dataset (zarr.Group): The Zarr group containing the dataset.
        idx (int): The sample index to extract.
        features: Iterable of feature names (keys) to extract from the dataset.
        indexers: Optional mapping ``feature_path -> indexer`` used to select
            feature values along the last axis.

    Returns:
        dict[str, Any]: Dictionary of variable features for the sample.
    """
    zarr_sample = zarr_dataset.zarr_group[f"sample_{idx:09d}"]
    if features is None:
        arrays = {
            zarr_dataset.feature_path(key): arr for key, arr in zarr_sample.arrays()
        }
    else:
        if isinstance(zarr_sample.store, LocalStore):
            # Much faster than ``array_keys``, which opens every array of the sample.
            keys = set(os.listdir(zarr_sample.store.root / zarr_sample.path))
        else:
            keys = set(zarr_sample.array_keys())
        arrays = {
            feat: zarr_sample[key]
            for feat in features
            if (key := flatten_path(feat)) in keys
        }

    indexers = indexers or {}
    out = {}

    for feat, arr in arrays.items():
        if feat in indexers:
            out[feat] = _decode(_apply_indexer(arr, indexers[feat], feat))
        else:
            out[feat] = _decode(arr)

    return out


def _decode(arr: Any) -> np.ndarray:
    """Load a Zarr array-like object, restoring strings."""
    arr = np.asarray(arr)
    # Numeric features are never uint8 (see ``infer_dtype``): only strings are.
    return decode_strings(arr.tobytes()) if arr.dtype == np.uint8 else arr


def _apply_indexer(arr: Any, indexer: Any, feat_name: str) -> np.ndarray:
    """Apply a last-axis indexer to a Zarr array-like object."""
    if indexer is None:  # pragma: no cover
        return np.asarray(arr)

    if arr.ndim == 0:
        raise ValueError(f"Cannot apply indexer to scalar feature '{feat_name}'")

    selector_prefix = (slice(None),) * (arr.ndim - 1)

    if isinstance(indexer, slice):
        return np.asarray(arr[selector_prefix + (indexer,)])

    idx = np.asarray(indexer, dtype=np.int64)
    if idx.ndim != 1:
        raise ValueError(
            f"Indexer for feature '{feat_name}' must be a 1D sequence or slice"
        )

    axis_size = int(arr.shape[-1])
    if np.any(idx >= axis_size) or np.any(idx < -axis_size):
        raise IndexError(
            f"Indexer for feature '{feat_name}' contains out-of-bounds values "
            f"for last axis of size {axis_size}"
        )

    return np.asarray(arr.oindex[selector_prefix + (idx,)])


def sample_to_var_sample_dict(zarr_sample: dict[str, Any]) -> dict[str, Any]:
    """Converts a Zarr sample to a variable sample dictionary.

    Args:
        zarr_sample (dict[str, Any]): The raw Zarr sample data.

    Returns:
        dict[str, Any]: The processed variable sample dictionary.
    """
    return {feat: _decode(arr) for feat, arr in zarr_sample.items()}
