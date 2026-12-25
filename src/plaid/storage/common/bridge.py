"""Common bridge utilities.

This module provides bridge functions for converting between PLAID samples and
storage formats, including flattening/unflattening and sample reconstruction.
"""

from collections.abc import Iterable
from typing import Any

import numpy as np

from plaid.containers.sample import Sample
from plaid.utils.cgns_helper import unflatten_cgns_tree

from .preprocessor import (
    DATA_ARRAY_TYPES,
    build_sample_dict,
    rebuild_time_nodes,
    select_stored_features,
)


def unflatten_path(key: str) -> str:
    """Unflattens a Zarr key by replacing underscores with slashes.

    Args:
        key (str): The flattened key with underscores.

    Returns:
        str: The unflattened key with slashes.
    """
    return key.replace("__", "/")


def flatten_path(key: str) -> str:
    """Flattens a path key by replacing slashes with underscores.

    Args:
        key (str): The path key to flatten.

    Returns:
        str: The flattened key with slashes replaced by underscores.
    """
    return key.replace("/", "__")


def encode_strings(values: np.ndarray) -> bytes:
    """Encode an array of strings as NUL-separated UTF-8 bytes.

    Args:
        values (np.ndarray): 1D array of Python strings, one per distinct time block.

    Returns:
        bytes: The encoded strings; a single string has no separator.

    Raises:
        ValueError: If a string contains a NUL character, which is the separator.
    """
    strings = values.tolist()
    if any("\0" in string for string in strings):
        raise ValueError(f"Strings with NUL characters cannot be stored: {strings}")
    return "\0".join(strings).encode("utf-8")


def decode_strings(raw: bytes) -> np.ndarray:
    """Decode bytes written by :func:`encode_strings`.

    Args:
        raw (bytes): NUL-separated UTF-8 strings.

    Returns:
        np.ndarray: 1D array of Python strings.
    """
    return np.array(raw.decode("utf-8").split("\0"))


def _as_integer_indexer(indexer: Any, feat_name: str) -> np.ndarray:
    """Convert a sequence of integers to a 1D int64 array, refusing other types."""
    idx = np.asarray(indexer)
    if isinstance(indexer, (list, tuple)) or idx.dtype == object:
        # NumPy hides mixed types: [True, 2] gives integers, [np.uint64(1), -1] floats.
        idx = np.asarray(indexer, dtype=object)
        is_integer = all(
            type(i) is int or np.asarray(i).dtype.kind in "iu" for i in idx.flat
        )
    else:
        is_integer = idx.size == 0 or np.issubdtype(idx.dtype, np.integer)

    if idx.ndim != 1:
        raise ValueError(
            f"Indexer for feature '{feat_name}' must be a 1D sequence or slice"
        )
    if not is_integer:
        raise TypeError(
            f"Indexer for feature '{feat_name}' must contain integers only, not "
            "booleans, floats or other types. Convert a boolean mask with "
            "np.flatnonzero(mask)."
        )
    bounds = np.iinfo(np.int64)
    if idx.size and (int(idx.min()) < bounds.min or int(idx.max()) > bounds.max):
        raise IndexError(
            f"Indexer for feature '{feat_name}' contains out-of-bounds values "
            "that do not fit in int64"
        )
    return idx.astype(np.int64)


def _apply_indexer(arr: np.ndarray, indexer: Any, feat_name: str) -> np.ndarray:
    """Apply a last-axis indexer to a numpy array."""
    if arr.ndim == 0:
        raise ValueError(f"Cannot apply indexer to scalar feature '{feat_name}'")

    if not isinstance(indexer, slice):
        indexer = _as_integer_indexer(indexer, feat_name)
    return np.asarray(arr[..., indexer])


def _split_dict(d: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a dictionary into values and times based on key suffixes.

    Args:
        d: Dictionary with keys that may end with '_times'.

    Returns:
        tuple: (vals, times) where vals has non-times keys, times has times keys.
    """
    vals = {}
    times = {}
    for k, v in d.items():
        if k.endswith("_times"):
            times[k[:-6]] = v
        else:
            vals[k] = v
    return vals, times


def _split_dict_feat(
    d: dict[str, Any], features_set: set[str]
) -> tuple[dict[str, Any], dict[str, Any]]:  # pragma: no cover
    """Split a dictionary into values and times, filtering by features set.

    Args:
        d: Dictionary with keys.
        features_set: Set of feature names to include.

    Returns:
        tuple: (vals, times) filtered by features_set.
    """
    vals = {}
    times = {}
    for k, v in d.items():
        if k.endswith("_times") and k[:-6] in features_set:
            times[k[:-6]] = v
        elif k in features_set:
            vals[k] = v
    return vals, times


def to_sample_dict(
    var_sample_dict: dict[str, Any],
    flat_cst: dict[str, Any],
    cgns_types: dict[str, str],
    features: list[str] | None = None,
    indexers: dict[str, Any] | None = None,
) -> dict[float, dict[str, Any]]:
    """Convert variable sample dict to time-based sample dict.

    Args:
        var_sample_dict: Variable features dictionary.
        flat_cst: Constant features dictionary.
        cgns_types: CGNS types dictionary.
        features: Optional list of features to include.
        indexers: Optional mapping ``feature_path -> indexer`` applied along the
            last axis of the feature at each time.

    Returns:
        dict: Time-based sample dictionary.
    """
    if flat_cst and isinstance(flat_cst[next(iter(flat_cst))], dict):
        raise ValueError(
            "did you provide the complete `flat_cst` instead of the one for the considered split?"
        )

    flat_dict = var_sample_dict | flat_cst

    return flat_dict_to_sample_dict(flat_dict, cgns_types, features, indexers)


def flat_dict_to_sample_dict(
    flat_dict: dict[str, Any],
    cgns_types: dict[str, str],
    features: list[str] | None = None,
    indexers: dict[str, Any] | None = None,
) -> dict[float, dict[str, Any]]:
    """Convert a flattened sample dict into a time-indexed flat-tree mapping.

    This function processes a single flattened sample dictionary where keys
    are feature paths or feature path suffixed with '_times' (holding time
    interval specs). It splits values and their corresponding time
    specifications, slices feature arrays per interval and groups features
    by their sample time into CGNS-style flattened trees.

    Args:
        flat_dict: Mapping of flattened feature paths to values or to time
            specifications (keys ending with '_times'). Time specifications
            must be sequences or arrays reshapeable to (-1, 3) rows of
            (time, start, end), see ``build_sample_dict``.
        cgns_types: Mapping from feature path to CGNS node type; used to
            determine which None-valued features should be preserved.
        features: Optional list of feature paths to include; if None all
            features are included.
        indexers: Optional mapping ``feature_path -> indexer`` applied along the
            last axis of the feature at each time.

    Returns:
        A dict mapping time (float) to a flattened tree dict (path -> array or None).

    Raises:
        ValueError: If a value or its times are missing, or if time intervals do not match the
            stored values, as in time-varying strings and 3D+ arrays written by
            older versions.
    """
    indexers = indexers or {}
    if features is None:
        row_val, row_tim = _split_dict(flat_dict)
    else:  # pragma: no cover
        features_set = set(features)
        row_val, row_tim = _split_dict_feat(flat_dict, features_set)

    keys = sorted(row_tim)

    # A node without value nor times is constant, but missing from this sample.
    missing = {k for k, v in row_val.items() if v is not None} - set(keys)
    if missing:
        raise ValueError(
            f"`flat_dict` has no '_times' entry for these features: {sorted(missing)}"
        )

    row_val = {k: row_val.get(k, None) for k in keys}
    row_tim = {k: row_tim[k] for k in keys}

    sample_flat_trees = {}
    paths_none = {}
    for (_path_t, times_struc), (path_v, val) in zip(
        row_tim.items(), row_val.items(), strict=True
    ):
        if times_struc is None:
            assert val is None
            if cgns_types[path_v] not in DATA_ARRAY_TYPES:
                paths_none[path_v] = None
        else:
            times_struc = np.array(times_struc, dtype=np.float64).reshape((-1, 3))
            if val is None and np.any(times_struc[:, 1] >= 0):
                raise ValueError(
                    f"The values of '{path_v}' are missing. If only some features "
                    "were downloaded, select them with the `features` argument of "
                    "`Converter.to_plaid` or `Converter.to_dict`."
                )
            last_end = int(times_struc[:, 2].max(initial=-1))
            if last_end != -1 and (val is None or last_end != val.shape[-1]):
                raise ValueError(
                    f"Time intervals of '{path_v}' do not match its stored values. "
                    "Time-varying strings (zarr or constant) and arrays with 3 or "
                    "more dimensions written by an older version of plaid are "
                    "corrupted: please regenerate the dataset."
                )
            for i, time in enumerate(times_struc[:, 0]):
                start = int(times_struc[i, 1])
                end = int(times_struc[i, 2])
                if end == -1:
                    end = None
                values = None if start == -1 or val is None else val[..., start:end]
                if values is not None:
                    if values.ndim == 1 and values.size and isinstance(values[0], str):
                        values = np.frombuffer(values[0].encode("utf-8"), dtype="|S1")
                    if indexers.get(path_v) is not None:
                        values = _apply_indexer(values, indexers[path_v], path_v)
                if time in sample_flat_trees:
                    sample_flat_trees[time][path_v] = values
                else:
                    sample_flat_trees[time] = {path_v: values}

    for time, tree in sample_flat_trees.items():
        bases = {k.split("/", 1)[0] for k in tree}

        for base in bases:
            tree.update(rebuild_time_nodes(base, time))

        tree["CGNSLibraryVersion"] = np.array([4.0], dtype=np.float32)

        tree.update(paths_none)

    return sample_flat_trees


def to_plaid_sample(
    sample_dict: dict[float, dict[str, Any]], cgns_types: dict[str, str]
) -> Sample:
    """Convert sample dict to PLAID Sample.

    Args:
        sample_dict: Time-based sample dictionary.
        cgns_types: CGNS types dictionary.

    Returns:
        Sample: The reconstructed PLAID Sample.
    """
    sample_data = {}
    for time, flat_tree in sample_dict.items():
        sample_data[time] = unflatten_cgns_tree(flat_tree, cgns_types)

    return Sample(data=sample_data)


def plaid_to_sample_dict(
    sample: Sample,
    variable_features: Iterable[str],
    constant_features: Iterable[str],
) -> dict[str, Any]:
    """Convert PLAID Sample to sample dict.

    Args:
        sample: The PLAID Sample.
        variable_features: List of variable feature names.
        constant_features: List of constant feature names.

    Returns:
        dict[str, Any]: sample_dict
    """
    sample_dict, _, _ = build_sample_dict(sample)

    var_sample_dict = select_stored_features(sample, sample_dict, variable_features)
    cst_sample_dict = {path: sample_dict.get(path, None) for path in constant_features}

    return cst_sample_dict | var_sample_dict
