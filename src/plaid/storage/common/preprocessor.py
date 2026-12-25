"""Common preprocessing utilities.

This module provides utilities for preprocessing PLAID samples into formats suitable
for storage, including flattening CGNS trees, inferring data types, and handling
parallel processing of sample shards.
"""

import hashlib
import logging
import multiprocessing as mp
import os
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from multiprocessing.managers import SyncManager
from queue import Empty
from threading import Thread
from typing import Any, Literal

import numpy as np
from tqdm import tqdm

from plaid.utils.cgns_helper import flatten_cgns_tree

from ...containers.sample import Sample
from ...containers.utils import _check_lost_name

logger = logging.getLogger(__name__)

# Nodes of these types are dropped when read without a value nor times.
DATA_ARRAY_TYPES = ("DataArray_t", "IndexArray_t")

# What decides if a dataset needs a ``format_version``, see ``uses_new_format``.
Trait = Literal[
    "no_value", "several_texts", "non_ascii", "several_nd_blocks", "empty", "missing"
]


def exit_with_parent(parent: Any) -> None:  # pragma: no cover - runs in workers
    """Make the current process exit within about a second of the death of its parent.

    Otherwise, a worker whose parent is killed waits forever for its next job.

    shortcut: a compiled function that holds the GIL delays the exit until it returns,
    use a signal sent by the system if such calls become long.

    Args:
        parent: Result of ``parent_process()``, from the library that started the
            current process (``multiprocessing`` or ``multiprocess``).
    """
    parent_pid = os.getppid()

    def wait_and_exit() -> None:
        # With ``fork``, other processes can hold the pipe read by ``is_alive`` open:
        # the change of parent pid does not depend on them.
        while parent.is_alive() and os.getppid() == parent_pid:
            parent.join(timeout=1)
        os._exit(1)

    Thread(target=wait_and_exit, daemon=True).start()


def _initialize_process(  # pragma: no cover - runs in workers
    initializer: Callable[[], None] | None = None,
) -> None:
    """Tie a process to its parent, then call ``initializer``."""
    exit_with_parent(mp.parent_process())
    if initializer is not None:
        initializer()


@contextmanager
def worker_pool(
    num_proc: int, worker_initializer: Callable[[], None] | None = None
) -> Iterator[ProcessPoolExecutor]:
    """Provide worker processes, stopped at once if an exception is raised.

    They also stop if the current process is killed, see ``exit_with_parent``.

    ``multiprocessing.Pool`` is not used since it waits forever for a dead worker.

    Args:
        num_proc: Number of processes.
        worker_initializer: Optional callable executed once when each worker starts.

    Yields:
        ProcessPoolExecutor: The pool to submit jobs to.

    Raises:
        RuntimeError: If a worker process died.
    """
    try:
        with ProcessPoolExecutor(
            num_proc, initializer=_initialize_process, initargs=(worker_initializer,)
        ) as pool:
            try:
                yield pool
            except BaseException:
                # Otherwise, leaving the pool waits for the running and queued jobs.
                # ``terminate_workers`` does it from Python 3.14 on.
                for process in list((pool._processes or {}).values()):
                    process.terminate()
                raise
    except BrokenProcessPool as error:
        raise RuntimeError(
            "A worker process died, so the parallel run was stopped and its output is "
            "incomplete. Likely causes: a crash in a compiled library, a process killed "
            "for lack of memory, or an error in `worker_initializer` (then logged "
            "above). Run it again, with a smaller `num_proc` if memory is short."
        ) from error


def infer_dtype(value: Any) -> dict[str, int | str]:
    """Infer canonical dtype schema from a value."""
    if value is None:  # pragma: no cover
        return {"dtype": "null", "ndim": 0}

    # Scalars
    if np.isscalar(value):  # pragma: no cover
        raise ValueError("CGNS should return arrays")

    # Arrays / lists
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.array(value)
        dtype = arr.dtype
        if np.issubdtype(dtype, np.floating):
            dt = str(dtype)
        elif np.issubdtype(dtype, np.int32):
            dt = "int32"
        elif np.issubdtype(dtype, np.int64):
            dt = "int64"
        elif np.issubdtype(dtype, np.str_):
            dt = "string"
        elif np.issubdtype(dtype, np.dtype("S1")):
            dt = "S1"
        else:  # pragma: no cover
            raise ValueError(f"Unrecognized scalar dtype: {dtype}")
        return {"dtype": dt, "ndim": arr.ndim}

    raise TypeError(f"Unsupported type: {type(value)}")  # pragma: no cover


def _decode_chars(path: str, value: np.ndarray) -> str:
    """Join a 1D array of characters, without the NUL padding found in CGNS files."""
    raw = value.tobytes().rstrip(b"\0")
    if b"\0" in raw:
        raise ValueError(
            f"Text of '{path}' has a NUL character before its end, which only the "
            f"'cgns' backend can store: {raw!r}"
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(
            f"Text of '{path}' is not valid UTF-8, only the 'cgns' backend can "
            f"store it: {raw!r}"
        ) from e


def _check_constant(path: str, value: np.ndarray) -> None:
    """Refuse a constant that ``save_constants_to_disk`` would truncate."""
    if value.dtype.kind == "U" and (
        value.ndim > 1 or any("\0" in text for text in value.tolist())
    ):
        reason = "strings must be 1D and without NUL character"
    elif value.dtype.kind == "S" and np.any(value.astype("S1") != value):
        reason = "bytes must be stored as single characters (dtype S1)"
    else:
        return
    raise ValueError(f"Constant feature '{path}' cannot be stored: {reason}")


def _merge_cgns_types(merged: dict[str, str], cgns_types: dict[str, str]) -> None:
    """Add ``cgns_types`` to ``merged``, as only one CGNS type is stored per path.

    Raises:
        ValueError: If a path already has another CGNS type.
    """
    for path, cgns_type in cgns_types.items():
        known = merged.setdefault(path, cgns_type)
        if known != cgns_type:
            raise ValueError(
                f"'{path}' has the CGNS type '{known}' in some samples or times and "
                f"'{cgns_type}' in others: use different names, or the 'cgns' backend"
            )


def rebuild_time_nodes(base: str, time: float) -> dict[str, np.ndarray]:
    """Build the ``Time`` nodes of a base, which are not stored but set when reading.

    Args:
        base: Name of the base.
        time: Time of the tree.

    Returns:
        dict[str, np.ndarray]: Mapping of flattened CGNS paths to values.
    """
    return {
        f"{base}/Time": np.array([1], dtype=np.int32),
        f"{base}/Time/IterationValues": np.array([1], dtype=np.int32),
        f"{base}/Time/TimeValues": np.array([time], dtype=np.float64),
    }


def _check_time_node(path: str, value: Any, time: float) -> None:
    """Refuse a node of ``<Base>/Time`` that reading would change or lose.

    A missing value is accepted, and so is another dtype or shape of the same value.
    """
    rebuilt = rebuild_time_nodes(path.split("/", 1)[0], time).get(path)
    if rebuilt is None:
        reason = "would be lost"
    else:
        if value is None:
            return
        actual = np.ravel(value)
        # A time stored in single precision differs from the same one in double
        dtype = actual.dtype if actual.dtype.kind == "f" else rebuilt.dtype
        if np.array_equal(actual, rebuilt.astype(dtype)):
            return
        reason = f"has value {value}, but would be read as {rebuilt}"
    raise ValueError(
        f"'{path}' {reason} at time {time}: only the 'cgns' backend stores the 'Time' "
        "node of a base. Use this backend, or store the data under another name, for "
        "example with `Sample.add_global`."
    )


def build_sample_dict(
    sample: Sample,
) -> tuple[dict[str, Any], set[str], dict[str, str]]:
    """Flatten a PLAID Sample's CGNS trees into Hugging Face–compatible arrays and metadata.

    The function traverses every CGNS tree stored in sample.data (keyed by time),
    produces a flattened mapping path -> primitive value for each time, and then builds
    compact numpy arrays suitable for storage in a Hugging Face Dataset. Repeated value
    blocks that are identical across times are deduplicated and referenced by start/end
    indices; companion "<path>_times" arrays describe, per time, the slice indices into
    the concatenated arrays.

    Args:
        sample (Sample): A PLAID Sample whose features contain one or more CGNS trees
            (sample.data maps time -> CGNSTree).

    Returns:
        tuple:
            - sample_dict (dict[str, Any]): Mapping of flattened CGNS paths to either a
              numpy array (concatenation of per-time blocks) or None. For each path
              there is also an entry "<path>_times" containing a flattened numpy array
              of triplets [time, start, end] (end == -1 indicates the block extends to
              the end of the array, start == -1 that the node exists at this time but has
              no value). Both entries are None for a node without value at any time, such
              as a FlowSolution_t, that exists at every time of the sample.
            - all_paths (list[str]): Sorted list of all considered variable feature paths
              (excluding ``<Base>/Time`` nodes and CGNSLibraryVersion).
            - sample_cgns_types (dict[str, str]): Mapping from path to CGNS node type
              (metadata produced by flatten_cgns_tree).

    Note:
        - Byte-array encoded strings (dtype ``"|S1"``) are handled by reassembling and
          storing the string as a single-element numpy array. Trailing NUL characters
          are padding, and are dropped.
        - Deduplication reduces storage when identical blocks recur across times.
        - Blocks are concatenated along their last axis, which is the only one whose
          size may change with time.
        - ``<Base>/Time``, its children and ``CGNSLibraryVersion`` are ignored: they are
          rebuilt when reading.

    Raises:
        ValueError: If a node of ``<Base>/Time`` would be changed or lost when reading,
            if a path ends with the reserved suffix "_times", if a feature
            changes CGNS type, dtype or leading dimensions between times, or if a text has a NUL
            character before its end, is not UTF-8 or is an array of several strings.
        TypeError: If a value is not a NumPy one.
    """
    sample_flat_trees = {}
    sample_cgns_types = {}
    all_paths = set()

    # --- Flatten CGNS trees ---
    for time, tree in sample.data.items():
        flat, cgns_types = flatten_cgns_tree(tree)
        sample_flat_trees[time] = flat

        for path, value in flat.items():
            if path.split("/")[1:2] == ["Time"]:
                _check_time_node(path, value, time)
            elif path != "CGNSLibraryVersion":
                all_paths.add(path)
                # A sample may have no ``Time`` node: reading adds it anyway.
                base = path.split("/", 1)[0]
                cgns_types[f"{base}/Time"] = "BaseIterativeData_t"
                cgns_types[f"{base}/Time/IterationValues"] = "DataArray_t"
                cgns_types[f"{base}/Time/TimeValues"] = "DataArray_t"

        _merge_cgns_types(sample_cgns_types, cgns_types)

    reserved = sorted(path for path in all_paths if path.endswith("_times"))
    if reserved:
        raise ValueError(
            f"Names ending with '_times' are reserved by the storage format, "
            f"please rename: {reserved}"
        )

    sample_dict = {}

    for path in all_paths:
        sample_dict[path] = None
        sample_dict[path + "_times"] = None

        known_values = {}
        values_acc, times_acc = [], []
        current_length = 0

        for time, flat in sample_flat_trees.items():
            if path not in flat:
                continue
            value = flat[path]
            if value is not None and not isinstance(value, (np.ndarray, np.generic)):
                raise TypeError(
                    f"'{path}' has a value of type {type(value).__name__}, which only "
                    "the 'cgns' backend may store: use a NumPy array"
                )
            if isinstance(value, np.ndarray):
                # The storage libraries do not take longlong for int64.
                value = value.view(value.dtype.str)
                if value.dtype.kind == "U" and value.ndim > 1:
                    raise ValueError(
                        f"'{path}' is a {value.ndim}D array of strings, which cannot "
                        "be stored: use a single string or an S1 array"
                    )

            # Handle byte-array encoded strings
            if (
                isinstance(value, np.ndarray)
                and value.dtype == np.dtype("|S1")
                and value.ndim == 1
            ):
                value_np = np.array([_decode_chars(path, value)])
                size = 1
            elif value is not None:
                if (
                    isinstance(value, np.ndarray)
                    and value.dtype.kind == "U"
                    and value.ndim == 1
                    and value.size > 1
                ):
                    raise ValueError(
                        f"'{path}' has {value.size} strings, but only the first one "
                        "would be stored: use a single string or an S1 array"
                    )
                value_np = value
                size = (
                    value.shape[-1]
                    if isinstance(value, np.ndarray) and value.ndim >= 1
                    else 1
                )
            else:
                times_acc.append([time, -1, -1])
                continue

            # Deduplicate identical arrays, which needs several times
            key = _hash_value(value_np) if len(sample_flat_trees) > 1 else None
            if key in known_values:
                start, end = known_values[key]  # pragma: no cover
            else:
                start, end = current_length, current_length + size
                known_values[key] = (start, end)
                values_acc.append(value_np)
                current_length = end

            times_acc.append([time, start, end])

        # Build arrays
        if values_acc:
            layouts = {
                ("string" if x.dtype.kind == "U" else str(x.dtype), x.shape[:-1])
                for x in values_acc
            }
            if len(layouts) > 1:
                raise ValueError(
                    f"Feature '{path}' changes dtype or leading dimensions between "
                    f"times, only its last dimension may vary: {sorted(layouts)}"
                )
            sample_dict[path] = np.concatenate(
                [np.atleast_1d(x) for x in values_acc], axis=-1
            )

            if len(known_values) == 1:
                for t in times_acc:
                    t[-1] = -1
            sample_dict[path + "_times"] = np.array(times_acc).flatten()
        elif (
            len(times_acc) < len(sample_flat_trees)
            or sample_cgns_types[path] in DATA_ARRAY_TYPES
        ):
            sample_dict[path + "_times"] = np.array(times_acc, dtype=float).flatten()

    # Convert lists to numpy arrays
    for k, v in sample_dict.items():
        if isinstance(v, list):
            sample_dict[k] = np.array(v)  # pragma: no cover

    return sample_dict, all_paths, sample_cgns_types


def select_stored_features(
    sample: Sample, sample_dict: dict[str, Any], features: Iterable[str]
) -> dict[str, Any]:
    """Select the variable features to store for one sample.

    Args:
        sample: The sample ``sample_dict`` was built from.
        sample_dict: Flattened sample returned by :func:`build_sample_dict`.
        features: Variable feature paths, including their "_times" companions.

    Returns:
        dict[str, Any]: Value of each feature, None if the sample does not have it.
            Times are always explicit, and empty for a node missing from the sample.
    """
    selected = {}
    for path in features:
        value = sample_dict.get(path)
        if value is None and path.endswith("_times"):
            times = sample.data if path in sample_dict else []
            value = np.array([[t, -1, -1] for t in times], dtype=float).flatten()
        selected[path] = value
    return selected


def _get_traits(value: np.ndarray | None, times: np.ndarray | None) -> set[Trait]:
    """List what plaid 1.1.0 may not read in a feature of :func:`build_sample_dict`."""
    if times is None:
        return {"no_value"}
    traits: set[Trait] = {"no_value"} if np.any(times[1::3] == -1) else set()
    if value is None:
        return traits
    size = value.size
    if value.dtype.kind == "U":
        texts = value.ravel().tolist()
        size = len("".join(texts))
        if len(texts) > 1:
            traits.add("several_texts")
        if not all(text.isascii() for text in texts):
            traits.add("non_ascii")
    elif value.ndim > 2 and np.any(times[2::3] != -1):
        traits.add("several_nd_blocks")
    if size == 0 and value.ndim == 1:
        traits.add("empty")
    return traits


def uses_new_format(
    backend: str,
    traits: dict[str, set[Trait]],
    variable_schema: dict[str, Any],
    flat_cst: dict[str, dict[str, Any]],
) -> bool:
    """Tell if a dataset is stored in a way that plaid 1.1.0 misreads.

    Empty 1D arrays of hf_datasets are not reported: plaid 1.1.0 fails on them anyway.

    Args:
        backend: ``'zarr'`` or ``'hf_datasets'``.
        traits: Traits of each feature, returned by :func:`preprocess`.
        variable_schema: Schema of the variable features.
        flat_cst: Constant features of each split.

    Returns:
        bool: True if ``infos.yaml`` must have a ``format_version``.
    """
    # Constant times of a node that is missing, or that has no value at some time
    for constants in flat_cst.values():
        for path, value in constants.items():
            if (
                path.endswith("_times")
                and value is not None
                and (value.size == 0 or np.any(value[1::3] == -1))
            ):
                return True

    is_zarr = backend == "zarr"
    # Paths such as "Global/a__b": plaid 1.1.0 reads any "__" of their zarr key as "/"
    if is_zarr and any(
        path.replace("/", "__").replace("__", "/") != path for path in variable_schema
    ):
        return True

    for path, found in traits.items():
        is_constant = path not in variable_schema
        # UTF-8 text, and blocks of 3D+ arrays joined along their last axis
        if found & {"non_ascii", "several_nd_blocks"}:
            return True
        # Variable 3D+ arrays, whose nested Arrow lists are read as objects
        if not is_zarr and variable_schema.get(path, {}).get("ndim", 0) > 2:
            return True
        # Variable zarr texts, which are read as ``uint8`` codes
        if is_zarr and variable_schema.get(path, {}).get("dtype") == "string":
            return True
        # Texts separated by NUL characters: Arrow stores them as a list instead
        if "several_texts" in found and is_constant:
            return True
        # Empty zarr arrays, which could not be written
        if "empty" in found and is_zarr and not is_constant:
            return True
        # Explicit times of a node without value: zarr stores nothing if it is missing
        if f"{path}_times" in variable_schema and (
            "no_value" in found or ("missing" in found and not is_zarr)
        ):
            return True
    return False


def _hash_value(value: Any) -> str:
    """Compute a hash for a value for deduplication.

    Args:
        value: The value to hash (np.ndarray or basic types).

    Returns:
        str: The SHA-256 hash of the value, including the dtype and shape of arrays.
    """
    if isinstance(value, np.ndarray):
        # SHA-256 is faster than MD5 on most processors.
        digest = hashlib.sha256(f"{value.dtype.str}{value.shape}".encode("ascii"))
        digest.update(np.ascontiguousarray(value))  # without copying the bytes
        return digest.hexdigest()
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def process_shard(
    generator_fn: Callable[..., Any],
    progress: Any,
    n_proc: int,
    shard_ids: Sequence[Any] | None = None,
    keep_values: bool = False,
) -> tuple[
    set[str],
    dict[str, str],
    dict[str, Any],
    dict[str, dict[str, str | bool | int | set]],
    dict[str, set[Trait]],
    int,
]:
    """Process a single shard of sample ids and collect per-shard metadata.

    This function drives a shard-level pass over samples produced by `generator_fn`.
    For each sample it:
    - flattens the sample into Hugging Face friendly arrays (build_sample_dict),
    - collects observed flattened paths,
    - aggregates CGNS type metadata,
    - infers Hugging Face feature types for each path,
    - detects per-path constants using a content hash,
    - updates progress (either a multiprocessing.Queue or a tqdm progress bar).

    Args:
        shard_ids (IndexArrayType): Sequence of sample ids (a single shard) to process.
        generator_fn (Callable): Generator function accepting a list of shard id sequences
            and yielding Sample objects for those ids.
        progress (Any): Progress reporter; either a multiprocessing.Queue (for parallel
            execution) or a tqdm progress bar object (for sequential execution).
        n_proc (int): Number of worker processes used by the caller (used to decide
            how to report progress).
        keep_values (bool): Whether to return the values that are constant in the shard.

    Returns:
        tuple:
            - split_all_paths (set[str]): Set of all flattened feature paths observed in the shard.
            - shard_global_cgns_types (dict[str, str]): Mapping path -> CGNS node type observed in the shard.
            - shard_global_feature_types (dict[str, Union[Value, Sequence]]): Inferred feature types per path.
            - split_constant_leaves (dict[str, dict]): Per-path metadata for constant detection. Each entry
              is a dict with keys "hashes" (set[str]), "count" (int) and "value", which is
              None for a path that varies in the shard or if ``keep_values`` is False.
            - traits (dict[str, set[Trait]]): Traits of each feature, see ``_get_traits``.
            - n_samples_processed (int): Number of samples processed in this shard.

    Raises:
        ValueError: If inconsistent feature types or CGNS types are detected for the same path
            within the shard, or if a backend would lose the name of a node.
    """
    split_constant_leaves = {}
    split_all_paths = set()
    shard_global_cgns_types = {}
    shard_global_feature_types = {}
    shard_traits: dict[str, set[Trait]] = {}

    if shard_ids is not None:
        generator = generator_fn([shard_ids])  # pragma: no cover
    else:
        generator = generator_fn()  # pragma: no cover

    n_samples = 0
    for sample in generator:
        sample_dict, all_paths, sample_cgns_types = build_sample_dict(sample)

        for path in all_paths - split_all_paths:
            for name in path.split("/"):
                _check_lost_name(name)

        split_all_paths.update(sample_dict.keys())
        _merge_cgns_types(shard_global_cgns_types, sample_cgns_types)

        # Feature type inference
        for path in all_paths:
            value = sample_dict[path]
            shard_traits.setdefault(path, set()).update(
                _get_traits(value, sample_dict[f"{path}_times"])
            )
            if value is None:
                continue
            try:
                inferred_dtype = infer_dtype(value)
            except ValueError as error:
                raise ValueError(
                    f"Feature '{path}' cannot be stored: {error}"
                ) from error
            if path not in shard_global_feature_types:
                shard_global_feature_types[path] = inferred_dtype
            elif shard_global_feature_types[path] != inferred_dtype:
                raise ValueError(
                    f"Feature type mismatch for {path} in shard"
                )  # pragma: no cover

        # Constant detection using **hash only**
        for path, value in sample_dict.items():
            h = _hash_value(value)
            if path not in split_constant_leaves:
                split_constant_leaves[path] = {
                    "hashes": {h},
                    "count": 1,
                    "value": value if keep_values else None,
                }
            else:
                entry = split_constant_leaves[path]
                entry["hashes"].add(h)
                entry["count"] += 1
                if len(entry["hashes"]) > 1:
                    entry["value"] = None  # free the memory

        # Progress
        if n_proc > 1:
            progress.put(1)  # pragma: no cover
        else:
            progress.update(1)

        n_samples += 1

    return (
        split_all_paths,
        shard_global_cgns_types,
        shard_global_feature_types,
        split_constant_leaves,
        shard_traits,
        n_samples,
    )


def _process_shard_debug(
    generator_fn: Callable[..., Any],
    progress_queue: Any,
    n_proc: int,
    shard_ids: Sequence[Any] | None,
    keep_values: bool,
) -> Any:  # pragma: no cover
    """Debug wrapper for process_shard that prints exceptions.

    Args:
        generator_fn: The generator function.
        progress_queue: Queue for progress tracking.
        n_proc: Number of processes.
        shard_ids: List of shard IDs.
        keep_values: Whether to return the values that are constant in the shard.

    Returns:
        The result of process_shard.
    """
    try:
        return process_shard(
            generator_fn, progress_queue, n_proc, shard_ids, keep_values
        )
    except Exception as e:
        logger.exception("Exception in worker for shards %s: %s", shard_ids, e)
        raise  # re-raise to propagate to main process


def preprocess_splits(
    generators: dict[str, Callable[..., Generator[Sample, None, None]]],
    gen_kwargs: dict[str, dict[str, Any]] | None = None,
    num_proc: int = 1,
    verbose: bool = True,
    worker_initializer: Callable[[], None] | None = None,
) -> tuple[
    dict[str, set[str]],
    dict[str, dict[str, Any]],
    dict[str, set[str]],
    dict[str, str],
    dict[str, Any],
    dict[str, int],
    dict[str, set[Trait]],
]:
    """Pre-process dataset splits: inspect samples to infer features, constants and CGNS metadata.

    This function iterates over the provided split generators (optionally in parallel),
    flattens each PLAID sample into Hugging Face friendly arrays, detects constant
    CGNS leaves (features identical across all samples in a split), infers global
    Hugging Face feature types, and aggregates CGNS type metadata.

    The work is sharded per-split and each shard is processed by `process_shard`.
    In parallel mode, progress is updated via a multiprocessing.Queue; otherwise a
    tqdm progress bar is used.

    Args:
        generators (dict[str, Callable]):
            Mapping from split name to a generator function. Each generator must
            accept a single argument (a sequence of shard ids) and yield PLAID samples.
        gen_kwargs (dict[str, dict[str, list[IndexArrayType]]]):
            Per-split kwargs used to drive generator invocation (e.g. {"train": {"shards_ids": [...]}}).
        num_proc (int, optional):
            Number of worker processes to use for shard-level parallelism. Defaults to 1.
        verbose (bool, optional):
            If True, displays progress bars. Defaults to True.
        worker_initializer (callable, optional):
            Callable executed once when each worker process starts. Defaults to None.

    Returns:
        tuple:
            - split_all_paths (dict[str, set[str]]):
                For each split, the set of all observed flattened feature paths (including "_times" keys).
            - split_flat_cst (dict[str, dict[str, Any]]):
                For each split, a mapping of constant feature path -> value (constant parts of the tree).
            - split_var_path (dict[str, set[str]]):
                For each split, the set of variable feature paths (non-constant).
            - global_cgns_types (dict[str, str]):
                Aggregated mapping from flattened path -> CGNS node type.
            - global_feature_types (dict[str, Union[Value, Sequence]]):
                Aggregated inferred Hugging Face feature types for each variable path.
            - split_n_samples (dict[str, int]):
                For each split, the total number of samples processed.
            - global_traits (dict[str, set[Trait]]):
                Traits of each feature, see ``_get_traits``, and "missing" if some samples
                do not have it.

    Raises:
        ValueError: If inconsistent feature types or CGNS types are detected across shards/splits.
        RuntimeError: If a worker process died or raised another exception.
    """
    global_cgns_types = {}
    global_feature_types = {}
    split_flat_cst = {}
    split_var_path = {}
    split_all_paths = {}
    split_n_samples = {}
    global_traits: dict[str, set[Trait]] = {}

    gen_kwargs_ = gen_kwargs or {split_name: {} for split_name in generators}

    for split_name, generator_fn in generators.items():
        shards_ids_list = gen_kwargs_[split_name].get("shards_ids", [None])
        n_proc = max(1, num_proc or len(shards_ids_list))
        # Constants are in every sample: keep their values from one shard only
        first = next(
            (i for i, ids in enumerate(shards_ids_list) if ids is None or len(ids)), 0
        )

        shards_data = []

        if n_proc == 1:
            with tqdm(
                disable=not verbose,
                desc=f"Pre-process split {split_name}",
            ) as pbar:
                for i, shard_ids in enumerate(shards_ids_list):
                    shards_data.append(
                        process_shard(
                            generator_fn,
                            pbar,
                            n_proc=1,
                            shard_ids=shard_ids,
                            keep_values=i == first,
                        )
                    )

        else:  # pragma: no cover
            # Parallel execution
            manager = SyncManager()
            manager.start(_initialize_process)
            progress_queue = manager.Queue()
            shards_data = []

            try:
                with worker_pool(n_proc, worker_initializer) as pool:
                    results = [
                        pool.submit(
                            _process_shard_debug,
                            generator_fn,
                            progress_queue,
                            n_proc,
                            shard_ids,
                            i == first,
                        )
                        for i, shard_ids in enumerate(shards_ids_list)
                    ]

                    total_samples = sum(len(shard) for shard in shards_ids_list)
                    completed = 0

                    with tqdm(
                        total=total_samples,
                        disable=not verbose,
                        desc=f"Pre-process split {split_name}",
                    ) as pbar:
                        while completed < total_samples:
                            try:
                                increment = progress_queue.get(timeout=0.5)
                                pbar.update(increment)
                                completed += increment
                            except Empty:
                                # Check for any crashed workers
                                for r in results:
                                    if r.done():
                                        try:
                                            r.result()  # will raise worker exception if any
                                        # invalid sample, or dead worker
                                        except (ValueError, BrokenProcessPool):
                                            raise
                                        except Exception as e:
                                            raise RuntimeError(
                                                f"Worker crashed: {e}"
                                            ) from e

                    # Collect all results
                    for r in results:
                        shards_data.append(r.result())

            finally:
                manager.shutdown()

        # Merge shard results
        split_all_paths[split_name] = set()
        split_constant_hashes = {}
        n_samples_total = 0

        for (
            all_paths,
            shard_cgns,
            shard_features,
            shard_constants,
            shard_traits,
            n_samples,
        ) in shards_data:
            split_all_paths[split_name].update(all_paths)
            _merge_cgns_types(global_cgns_types, shard_cgns)
            for path, traits in shard_traits.items():
                global_traits.setdefault(path, set()).update(traits)

            for path, inferred_dtype in shard_features.items():
                if path not in global_feature_types:
                    global_feature_types[path] = inferred_dtype
                elif global_feature_types[path] != inferred_dtype:
                    raise ValueError(  # pragma: no cover
                        f"Feature type mismatch for {path} in split {split_name}"
                    )

            for path, entry in shard_constants.items():
                if path not in split_constant_hashes:
                    split_constant_hashes[path] = entry
                else:  # pragma: no cover
                    existing = split_constant_hashes[path]
                    existing["hashes"].update(entry["hashes"])
                    existing["count"] += entry["count"]

            n_samples_total += n_samples

        split_n_samples[split_name] = n_samples_total
        for path, entry in split_constant_hashes.items():
            if path in global_traits and entry["count"] < n_samples_total:
                global_traits[path].add("missing")

        # Determine truly constant paths (same hash across all samples). A split
        # with a single sample has no cross-sample repetition to prove that a
        # value is constant. Keep only None-valued structural paths as constants
        # so sample-based backends still have typed per-sample data columns.
        # this make possible to work with dataset with only one sample
        if n_samples_total <= 1:
            constant_paths = [
                p
                for p, entry in split_constant_hashes.items()
                if entry["value"] is None
            ]
        else:
            constant_paths = [
                p
                for p, entry in split_constant_hashes.items()
                if len(entry["hashes"]) == 1 and entry["count"] == n_samples_total
            ]

        split_flat_cst[split_name] = {
            p: split_constant_hashes[p]["value"] for p in sorted(constant_paths)
        }
        split_var_path[split_name] = {
            p
            for p in split_all_paths[split_name]
            if p not in split_flat_cst[split_name]
        }

    global_feature_types = {
        p: global_feature_types[p] for p in sorted(global_feature_types)
    }
    for path, traits in global_traits.items():
        if any(path not in paths for paths in split_all_paths.values()):
            traits.add("missing")

    return (
        split_all_paths,
        split_flat_cst,
        split_var_path,
        global_cgns_types,
        global_feature_types,
        split_n_samples,
        global_traits,
    )


def preprocess(
    generators: dict[str, Callable[..., Generator[Sample, None, None]]],
    gen_kwargs: dict[str, dict[str, Any]] | None = None,
    num_proc: int = 1,
    verbose: bool = True,
    worker_initializer: Callable[[], None] | None = None,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, int],
    dict[str, str],
    dict[str, set[Trait]],
]:
    """Preprocess generators to extract schemas and metadata.

    Args:
        generators: Dict of split generators.
        gen_kwargs: Optional generator kwargs for parallel processing.
        num_proc: Number of processes.
        verbose: Whether to show progress.
        worker_initializer: Optional callable executed once when each worker
            process starts. It must be picklable when using the ``spawn`` start
            method.

    Returns:
        tuple: A 6-tuple ``(split_flat_cst, variable_schema, constant_schema,
            split_n_samples, global_cgns_types, traits)``, where ``traits`` is used
            by :func:`uses_new_format`.

    Raises:
        ValueError: If the samples have features that cannot be stored.
    """
    (
        split_all_paths,
        split_flat_cst,
        split_var_path,
        global_cgns_types,
        global_feature_types,
        split_n_samples,
        traits,
    ) = preprocess_splits(
        generators,
        gen_kwargs,
        num_proc,
        verbose,
        worker_initializer,
    )

    # --- build features ---
    var_features = set().union(*split_var_path.values())
    for path in [p for p in var_features if not p.endswith("_times")]:
        # A missing value does not tell whether the node exists: store its times.
        if any(cst.get(path, 0) is None for cst in split_flat_cst.values()):
            var_features.add(path + "_times")
        # Only the times of a node that never has a value can vary.
        if path not in global_feature_types:
            var_features.remove(path)
            for cst in split_flat_cst.values():
                cst[path] = None

    if not var_features:
        # Backends need one variable feature to store the samples.
        var_features.update(
            sorted(
                path
                for paths in split_all_paths.values()
                for path in paths
                if path.endswith("_times")
            )[:1]
        )
    var_features = sorted(var_features)

    for split_name in split_flat_cst:
        for path in var_features:
            if not path.endswith("_times") and path not in split_all_paths[split_name]:
                # Empty times mark a node missing from the whole split.
                split_flat_cst[split_name][path + "_times"] = (
                    None if global_cgns_types[path] in DATA_ARRAY_TYPES else np.empty(0)
                )
            if path in split_flat_cst[split_name]:
                split_flat_cst[split_name].pop(path)  # pragma: no cover
        for path, value in split_flat_cst[split_name].items():
            if value is not None:
                _check_constant(path, value)

    cst_features_by_split = {
        split_name: sorted(cst.keys()) for split_name, cst in split_flat_cst.items()
    }

    def _build_schema(feature_list: list[str], split_flat_cst=None) -> dict:
        schema = {}
        for path in feature_list:
            if split_flat_cst and split_flat_cst[path] is None:
                schema[path] = {"dtype": None}
            elif path.endswith("_times"):
                schema[path] = {"dtype": "float64", "ndim": 1}
            else:
                schema[path] = global_feature_types[path]
        return schema

    variable_schema = _build_schema(var_features)
    constant_schema = {
        split: _build_schema(cst_features_by_split[split], flat_cst)
        for split, flat_cst in split_flat_cst.items()
    }

    return (
        split_flat_cst,
        variable_schema,
        constant_schema,
        split_n_samples,
        global_cgns_types,
        traits,
    )
