"""Common storage writer utilities.

This module provides common utilities for writing samples, dataset metadata, problem definitions,
and other auxiliary files to disk or uploading them to Hugging Face Hub. It handles
serialization of infos, problem definitions, and dataset tree structures, and the dataset
card of the backends that write one folder per sample.
"""

import glob
import io
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import as_completed
from contextlib import contextmanager, suppress
from itertools import accumulate
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np
import yaml
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    DatasetCard,
    HfApi,
)
from huggingface_hub.errors import RepositoryNotFoundError
from tqdm import tqdm

from ...containers.sample import Sample
from ...infos import Infos
from ...problem_definition import ProblemDefinition
from .bridge import encode_strings, flatten_path
from .preprocessor import worker_pool

logger = logging.getLogger(__name__)


# ------------------------------------------------------
# Write samples
# ------------------------------------------------------


def _write_batch(args: tuple) -> int:  # pragma: no cover
    """Write one shard (batch) of samples in a worker process.

    args = (write_sample, gen_func, batch, start_index)
    Returns: number of samples written.
    """
    write_sample, gen_func, batch, start_index = args

    written = 0
    # Keep original semantics: gen_func expects a list of batches
    for sample in gen_func([batch]):
        write_sample(sample, sample_counter=start_index + written)
        written += 1

    return written


def write_split(
    split_name: str,
    gen_func: Callable[..., Generator[Sample, None, None]],
    write_sample: Callable[..., None],
    batch_ids_list: list,
    num_proc: int = 1,
    verbose: bool = False,
    worker_initializer: Callable[[], None] | None = None,
) -> None:
    """Write the samples of one split, sequentially or in parallel.

    Args:
        split_name: Name of the split.
        gen_func: Generator function yielding the samples of a list of batches, or all
            samples when called without argument.
        write_sample: Callable writing one sample, called with the sample and its index
            in the split as ``sample_counter``. In parallel mode, it must be picklable.
        batch_ids_list: Batches of sample identifiers, may be empty if ``num_proc`` is 1.
        num_proc: Number of processes.
        verbose: Whether to show progress.
        worker_initializer: Optional callable executed once when each worker process
            starts. It must be picklable when using the ``spawn`` start method.

    Raises:
        ValueError: If ``num_proc > 1`` without batches.
        RuntimeError: If a worker process died.
    """
    if num_proc > 1 and not batch_ids_list:
        raise ValueError(
            f"Parallel mode requires gen_kwargs['{split_name}']['shards_ids'] "
            "to be provided and non-empty."
        )

    with tqdm(
        total=sum(len(batch) for batch in batch_ids_list) or None,
        desc=f"Writing {split_name} split",
        disable=not verbose,
    ) as pbar:
        if num_proc > 1:
            # deterministic start indices (prefix sums)
            # (one more than the batches: the last one is the total)
            start_indices = accumulate(map(len, batch_ids_list), initial=0)
            jobs = [
                (write_sample, gen_func, batch, start_index)
                for batch, start_index in zip(
                    batch_ids_list, start_indices, strict=False
                )
            ]

            with worker_pool(num_proc, worker_initializer) as pool:
                futures = [pool.submit(_write_batch, job) for job in jobs]
                for future in as_completed(futures):
                    pbar.update(future.result())
        else:
            samples = gen_func(batch_ids_list) if batch_ids_list else gen_func()
            for index, sample in enumerate(samples):
                write_sample(sample, sample_counter=index)
                pbar.update(1)


# ------------------------------------------------------
# Write to disk
# ------------------------------------------------------


def check_split_name(name: str) -> None:
    """Check that a split name can be stored by all backends.

    Args:
        name: Name of the split.

    Raises:
        ValueError: If the name does not follow the rule of ``datasets``.
    """
    if not re.fullmatch(r"\w+(\.\w+)*", name) or name.lower() == "all":
        raise ValueError(
            f"Invalid split name: {name!r}. Use only letters, digits and underscores, "
            "or several such words separated by single dots, and not 'all', which "
            "means all splits."
        )


@contextmanager
def prepare_folder(output_folder: Path, overwrite: bool) -> Iterator[Path]:
    """Provide the folder to write a dataset into, replacing an existing one on success.

    An existing dataset is only replaced once the new one is complete: the latter is
    first written in a temporary sibling folder, removed on failure. If only the final
    replacement fails, both datasets are kept.

    Args:
        output_folder: Path to the output directory. A link to a directory is followed.
        overwrite: If True, an existing directory is replaced.

    Yields:
        Path: ``output_folder``, or the temporary folder if there is data to replace.

    Raises:
        FileExistsError: If ``output_folder`` exists and is not a directory.
        ValueError: If it is not empty and ``overwrite`` is False.
    """
    if not output_folder.is_dir():
        if output_folder.exists() or output_folder.is_symlink():
            raise FileExistsError(f"{output_folder} exists and is not a directory")
        yield output_folder
        return
    if not any(output_folder.iterdir()):
        yield output_folder
        return
    if not overwrite:
        raise ValueError(
            f"directory {output_folder} already exists and is not empty. Set `overwrite` to True if needed."
        )

    target = output_folder.resolve()
    with tempfile.TemporaryDirectory(
        prefix=f".{target.name}-", dir=target.parent
    ) as tmp:
        staged = Path(tmp) / "dataset"
        yield staged
        # Outside of ``tmp``, so that its cleanup can never remove the old dataset.
        backup = Path(f"{tmp}-old")
        try:
            target.rename(backup)
            staged.rename(target)
        except BaseException:
            try:
                if backup.exists() and not target.exists():
                    logger.error(f"Cannot write {target}, restoring it from {backup}.")
                    backup.rename(target)
            finally:
                if staged.exists():  # writing it may have taken hours
                    kept = staged.rename(f"{tmp}-new")
                    logger.error(
                        f"Cannot replace {target}, the new dataset is kept in {kept}. "
                        "Windows cannot replace a dataset that is still loaded."
                    )
            raise
    logger.warning(f"Existing {output_folder} directory has been reset.")
    try:
        shutil.rmtree(backup)
    except OSError as error:
        logger.warning(f"Cannot remove the old dataset {backup}: {error}")


# What ``save_to_disk`` writes before ``infos.yaml``.
_WRITTEN_NAMES = (
    "cgns_types.yaml",
    "constants",
    "data",
    "problem_definitions",
    "variable_schema.yaml",
)


@contextmanager
def remove_on_failure(folder: Path) -> Iterator[None]:
    """Remove the incomplete dataset written in ``folder`` if an exception is raised.

    Other files are kept, as well as a dataset completed meanwhile by another writer.

    Args:
        folder: Missing or empty directory. It is kept if it exists, as well as its parents.
    """
    created = [path for path in (folder, *folder.parents) if not path.exists()]
    try:
        yield
    except BaseException:
        if not (folder / "infos.yaml").exists():
            for path in (folder / name for name in _WRITTEN_NAMES):
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    with suppress(OSError):  # missing
                        path.unlink()
        for path in created:
            with suppress(OSError):  # missing, or used by something else
                path.rmdir()
        raise


def save_infos_to_disk(path: str | Path, infos: Infos) -> None:
    """Save dataset infos as a YAML file to disk.

    Args:
        path (Union[str, Path]): The directory path where ``infos.yaml`` will be saved.
        infos (Infos): Dataset infos to write.
    """
    infos.save_to_file(Path(path) / "infos.yaml")


def check_problem_definitions(pb_defs: object) -> dict[str, ProblemDefinition]:
    """Check problem definitions, whose identifiers are used as file names.

    Args:
        pb_defs: Mapping from problem definition identifiers to definitions.

    Returns:
        dict[str, ProblemDefinition]: ``pb_defs``.

    Raises:
        TypeError: If ``pb_defs`` is not a dictionary of definitions.
        ValueError: If an identifier is not a plain file name.
    """
    if isinstance(pb_defs, ProblemDefinition):
        raise TypeError(
            "pb_defs must be a dict[str, ProblemDefinition]; "
            "use the dictionary key as the problem identifier."
        )
    if not isinstance(pb_defs, dict):
        raise TypeError("pb_defs must be a dict[str, ProblemDefinition]")

    for name, pb_def in pb_defs.items():
        if not isinstance(name, str) or not name:
            raise TypeError("Problem definition identifiers must be non-empty strings")
        if not isinstance(pb_def, ProblemDefinition):
            raise TypeError("pb_defs values must be ProblemDefinition instances")
        # The rules of Windows also cover the separator of the other systems.
        if name == ".." or PureWindowsPath(name).name != name:
            raise ValueError(
                f"Invalid problem definition identifier: {name!r}. It is used as a "
                "file name: it cannot be a path."
            )
    return pb_defs


def save_problem_definitions_to_disk(
    path: str | Path,
    pb_defs: object,
) -> None:
    """Save ProblemDefinitions to disk.

    Args:
        path (Union[str, Path]): The directory path for saving.
        pb_defs: Mapping from problem definition identifiers to definitions. An
            identifier is used as a file name and cannot be a path.
    """
    checked = check_problem_definitions(pb_defs)
    target_dir = Path(path) / "problem_definitions"
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, pb_def in checked.items():
        pb_def.save_to_file(target_dir / name)


def save_constants_to_disk(
    path: str | Path,
    constant_schema: dict[str, Any],
    flat_cst: dict[str, Any],
) -> None:
    """Write constant features to disk under <path>/constants/.

    For each split in flat_cst this creates a directory:
      <path>/constants/<split>/
        - data.mmap            : concatenated raw bytes of all constants for that split
        - layout.json          : mapping constant_name -> {'offset': int, 'shape': [...] } or None
        - constant_schema.yaml : the provided schema for that split (dtype and ndim)

    Behavior:
      - Numeric constants are written as their C-order bytes.
      - String constants are written as ASCII bytes, shape recorded as [nbytes]. Strings
        that vary with time are separated by NUL bytes.
      - If a schema entry's dtype is None, the layout entry is set to None and no bytes are written.

    Args:
        path (str | Path): Root dataset directory where "constants" will be created.
        constant_schema (dict): Mapping split -> {constant_name: {'dtype': str | None, 'ndim': int, ...}}.
        flat_cst (dict): Mapping split -> {constant_name: numpy array | None} containing values to save.

    Returns:
        None: This function does not return a value.

    Raises:
        ValueError: if a numeric array does not match the expected ndim.
        OSError / IOError: on file system write errors.
    """
    for split in flat_cst:
        layout = {}
        offset = 0

        cst_path = Path(path) / "constants" / split
        cst_path.mkdir(parents=True, exist_ok=True)

        with open(cst_path / "data.mmap", "wb") as f:
            for key, spec in constant_schema[split].items():
                dtype = spec["dtype"]

                if dtype is None:
                    layout[key] = None
                    continue

                value = flat_cst[split][key]

                # -----------------
                # STRING CASE
                # -----------------
                if dtype == "string":
                    raw = encode_strings(np.asarray(value))
                    f.write(raw)

                    nbytes = len(raw)
                    layout[key] = {
                        "offset": offset,
                        "shape": [nbytes],
                        "dtype": "|S1",
                    }

                # -----------------
                # NUMERIC CASE
                # -----------------
                else:
                    arr = np.asarray(value)
                    if arr.ndim != spec["ndim"]:
                        raise ValueError(
                            f"flat_cst['{split}']['{key}'] has {arr.ndim} dimensions, "
                            f"but constant_schema declares {spec['ndim']}"
                        )

                    # Enforce schema dtype (e.g. float32 for floating leaves),
                    # little-endian, contiguous. This keeps constants aligned
                    # with the dtype declared in constant_schema.yaml (and with
                    # the variable side, which is stored as float32 for floats).
                    target_dtype = np.dtype(spec["dtype"]).newbyteorder("<")
                    arr = np.ascontiguousarray(arr, dtype=target_dtype)

                    f.write(arr.tobytes(order="C"))

                    shape = list(arr.shape)
                    nbytes = arr.nbytes

                    layout[key] = {
                        "offset": offset,
                        "shape": shape,
                        "dtype": arr.dtype.str,
                    }

                offset += nbytes

        with open(cst_path / "layout.json", "w") as f:
            json.dump(layout, f, indent=2)

        with open(cst_path / "constant_schema.yaml", "w", encoding="utf-8") as f:
            yaml.dump(constant_schema[split], f, sort_keys=False)


def save_metadata_to_disk(
    path: str | Path,
    flat_cst: dict[str, Any],
    variable_schema: dict[str, Any],
    constant_schema: dict[str, Any],
    cgns_types: dict[str, Any],
) -> None:
    """Save the structure of a dataset tree to disk.

    This function writes the constant part of the tree and its key mappings to files
    in the specified directory. The constant part is serialized as a pickle file,
    while the key mappings are saved in YAML format.

    Args:
        path (Union[str, Path]): Directory path where the tree structure files will be saved.
        flat_cst (dict): Dictionary containing the constant part of the tree.
        variable_schema (dict): Dictionary containing the variable schema.
        constant_schema (dict): Dictionary containing the constant schema.
        cgns_types (dict): Dictionary containing CGNS types.

    Returns:
        None
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    save_constants_to_disk(path, constant_schema, flat_cst)

    with open(path / "variable_schema.yaml", "w", encoding="utf-8") as f:
        yaml.dump(variable_schema, f, sort_keys=False)

    with open(path / "cgns_types.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cgns_types, f, sort_keys=False)


# ------------------------------------------------------
# Push to hub
# ------------------------------------------------------


def push_local_datasetdict_to_hub(
    repo_id: str,
    local_dir: str | Path,
    num_workers: int = 1,  # noqa: ARG001
) -> None:
    """Push the data of a local zarr or CGNS dataset to Hugging Face Hub.

    The repository is created if needed. Large folders are uploaded in several commits,
    and calling this function again resumes an interrupted upload.

    Args:
        repo_id: The repository ID.
        local_dir: Local directory path.
        num_workers: No effect, ``huggingface_hub`` manages the parallelism. Kept for
            compatibility and for the backends that use it.
    """
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=local_dir,
        repo_id=repo_id,
        repo_type="dataset",
        ignore_patterns=["*.tmp"],
        allow_patterns=["data/*"],
    )


def find_stale_files_on_hub(
    repo_id: str, local_dir: str | Path, infos: Infos, delete_stale: bool
) -> list[str]:
    """List the files of samples on the Hub that a local dataset no longer has.

    Only the files that the zarr and CGNS backends write are listed, in all splits:
    ``data/<split>/sample_<index>/**`` and ``data/<split>/zarr.json``. With the
    hf_datasets backend, ``datasets`` replaces the content of ``data/`` by itself: the
    list is empty, and a push that would delete something else is refused.

    Args:
        repo_id: The repository ID, which may not exist yet.
        local_dir: Local directory of the dataset to push.
        infos: Infos of the dataset to push.
        delete_stale: Whether the stale files will be deleted. If not, whole samples are
            only reported by a warning.

    Returns:
        Paths of the stale files in the repository.

    Raises:
        ValueError: If the local dataset is incomplete and ``delete_stale`` is True, if
            stale files would be mixed with those of a pushed sample and it is False, or
            if ``datasets`` would delete files that it must not.
    """
    try:
        remote = HfApi().list_repo_files(repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        return []
    remote = [name for name in remote if name.startswith("data/")]

    if infos.storage_backend == "hf_datasets":
        shard = re.compile(r"data/([^/]+)-\d{5}-of-\d{5}[^/]*\.parquet")
        lost = [
            name
            for name in remote
            if not (match := shard.fullmatch(name))
            or not (delete_stale or match[1] in infos.num_samples)
        ]
        if lost:
            raise ValueError(
                f"Pushing with the 'hf_datasets' backend would delete {len(lost)} files "
                f"of '{repo_id}' that are not in the splits to push: {lost[:10]}. Pass "
                "delete_stale=True to delete the removed splits, and move the files that "
                "are not parquet shards out of 'data/'."
            )
        return []

    sample_file = re.compile(r"data/[^/]+/(zarr\.json|sample_\d{9,}/.+)")
    local_dir = Path(local_dir)
    stale = [
        name
        for name in remote
        if sample_file.fullmatch(name) and not (local_dir / name).is_file()
    ]
    if stale and delete_stale:
        _check_complete(local_dir, infos, stale)
    elif stale:
        folders = sorted({"/".join(name.split("/")[:3]) for name in stale})
        mixed = [folder for folder in folders if (local_dir / folder).is_dir()]
        if mixed:
            raise ValueError(
                f"{len(mixed)} samples of '{repo_id}' have files that are not in "
                f"{local_dir}, which would be mixed with the pushed ones: "
                f"{', '.join(mixed[:10])}{', ...' if len(mixed) > 10 else ''}. Pass "
                "delete_stale=True to delete the files that the local dataset does not "
                "have, or push to another repository."
            )
        logger.warning(
            f"'{repo_id}' keeps {len(stale)} stale files that are not in {local_dir}, "
            f"in {len(folders)} places: {', '.join(folders[:10])}"
            f"{', ...' if len(folders) > 10 else ''}. They will be downloaded with the "
            "dataset. Pass delete_stale=True to delete them."
        )
    return stale if delete_stale else []


def _check_complete(local_dir: Path, infos: Infos, stale: list[str]) -> None:
    """Refuse a partial copy, whose missing samples or features would look stale."""
    missing = [
        f"data/{split}/sample_{index:09d}"
        for split, n_samples in infos.num_samples.items()
        for index in range(n_samples)
        if not (local_dir / f"data/{split}/sample_{index:09d}").is_dir()
    ]
    if infos.storage_backend == "zarr":
        with open(local_dir / "variable_schema.yaml", encoding="utf-8") as f:
            keys = {flatten_path(path) for path in yaml.safe_load(f)}
        # A feature of the schema is stored in one sample at least.
        missing += [
            key
            for key in sorted(
                keys & {part for s in stale for part in s.split("/")[3:4]}
            )
            if not any(local_dir.glob(f"data/*/sample_*/{glob.escape(key)}"))
        ]
    if missing:
        raise ValueError(
            f"{local_dir} is incomplete, delete_stale=True would delete data that is "
            f"not stale. Missing: {missing[:10]}"
        )


def push_infos_to_hub(
    repo_id: str, infos: Infos, stale_files: Sequence[str] = ()
) -> None:
    """Upload dataset infos.yaml to a Hugging Face dataset repository.

    Serializes the provided ``infos`` to YAML using :class:`Infos` and uploads
    it as ``infos.yaml`` to the target ``repo_id`` using the HfApi.

    Args:
        repo_id (str): Hugging Face dataset repository identifier (e.g. "user/repo").
        infos (Infos): Dataset infos to upload.
        stale_files (Sequence[str]): Files of the repository to delete in the same
            commit, so that the declared number of samples always has its samples.

    Raises:
        ValueError: If ``infos`` is an empty mapping.
        OSError / IOError: If the upload fails due to I/O errors or network problems.
    """
    api = HfApi()
    with tempfile.TemporaryDirectory(prefix="plaid_infos_") as tmp_dir:
        tmp_path = Path(tmp_dir) / "infos.yaml"
        infos.save_to_file(tmp_path)
        with open(tmp_path, "rb") as f:
            yaml_buffer = io.BytesIO(f.read())
    if stale_files:
        api.create_commit(
            repo_id,
            operations=[
                CommitOperationAdd("infos.yaml", yaml_buffer),
                *(CommitOperationDelete(name, is_folder=False) for name in stale_files),
            ],
            repo_type="dataset",
            commit_message="Upload infos.yaml and delete stale samples",
        )
        return
    api.upload_file(
        path_or_fileobj=yaml_buffer,
        path_in_repo="infos.yaml",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload infos.yaml",
    )


def push_local_problem_definitions_to_hub(
    repo_id: str,
    path: Path | str,
) -> None:  # pragma: no cover (not tested in unit tests)
    """Upload local ProblemDefinitions to a Hugging Face dataset repository.

    This function uploads the entire local ``problem_definitions/`` directory
    located under ``path`` to the target Hugging Face dataset repository using
    ``HfApi.upload_folder``.

    Expected local layout:

        <path>/
            problem_definitions/
                <name_1>
                <name_2>
                ...

    Each problem definition is assumed to already be serialized on disk
    (e.g. via ``ProblemDefinition.save_to_file``). The function performs a
    directory-level upload and does not inspect, validate, or re-serialize
    individual problem definitions.

    Args:
        repo_id (str):
            Hugging Face dataset repository identifier
            (e.g. ``"username/dataset_name"``).

        path (Union[Path, str]):
            Root dataset directory containing the ``problem_definitions/`` folder.

    Notes:
        - Upload is atomic at the folder level.
        - Existing files in ``problem_definitions/`` on the Hub may be overwritten.
        - Uses ``repo_type="dataset"``.
        - Not covered by unit tests (``pragma: no cover``).

    Raises:
        OSError / IOError:
            If the local folder does not exist or an upload error occurs.
    """
    path = Path(path)

    api = HfApi()

    try:
        api.upload_folder(
            folder_path=path / Path("problem_definitions"),
            repo_id=repo_id,
            repo_type="dataset",
            path_in_repo="problem_definitions",
            commit_message="Upload problem_definitions",
        )
    except ValueError:
        logger.info(f"No problem definition in folder {path}")


def push_local_metadata_to_hub(
    repo_id: str,
    path: Path | str,
) -> None:  # pragma: no cover (not tested in unit tests)
    """Upload locally stored dataset metadata to a Hugging Face dataset repository.

    This function uploads the structural metadata of a PLAID dataset from disk
    to a Hugging Face Hub *dataset* repository. The upload consists of:

      1. The ``constants/`` directory, containing:
         - ``data.mmap`` files with concatenated constant values,
         - ``layout.json`` files describing byte offsets and shapes,
         - ``constant_schema.yaml`` files describing constant dtypes and dimensions,
         organized per dataset split.

      2. ``variable_schema.yaml``, describing the schema of variable (sample-dependent)
         features.

      3. ``cgns_types.yaml``, describing CGNS node types associated with dataset paths.

    All metadata files are assumed to have been previously generated on disk
    (e.g. via ``save_metadata_to_disk``). This function performs no validation,
    transformation, or serialization; it strictly uploads existing files.

    Expected local layout::

        <path>/
            constants/
                <split>/
                    data.mmap
                    layout.json
                    constant_schema.yaml
            variable_schema.yaml
            cgns_types.yaml

    Args:
        repo_id (str):
            Hugging Face dataset repository identifier
            (e.g. ``"username/dataset_name"``).

        path (Union[Path, str]):
            Root dataset directory containing the metadata files.

    Notes:
        - Uploads use ``repo_type="dataset"``.
        - Folder uploads may overwrite existing files on the Hub.
        - The operation is atomic per uploaded artifact
          (``constants/`` folder, individual YAML files).
        - Not covered by unit tests (``pragma: no cover``).

    Raises:
        OSError / IOError:
            If required local files are missing or if an upload error occurs.
    """
    api = HfApi()

    path = Path(path)

    # constant part of the tree
    api.upload_folder(
        folder_path=path / "constants",
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo="constants",
        commit_message="Upload constants (memmap + layout)",
    )

    # variable_schema
    api.upload_file(
        path_or_fileobj=path / "variable_schema.yaml",
        path_in_repo="variable_schema.yaml",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload variable_schema.yaml",
    )

    # cgns_types
    api.upload_file(
        path_or_fileobj=path / "cgns_types.yaml",
        path_in_repo="cgns_types.yaml",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload cgns_types.yaml",
    )


def configure_dataset_card(
    repo_id: str,
    infos: Infos,
    local_dir: str | Path,
    viewer: bool | None = None,  # noqa: ARG001
    pretty_name: str | None = None,
    dataset_long_description: str | None = None,
    illustration_urls: list[str] | None = None,
    arxiv_paper_urls: list[str] | None = None,
) -> None:  # pragma: no cover
    """Configures and pushes a dataset card to Hugging Face Hub for a zarr or CGNS dataset.

    This function generates a dataset card in YAML format with metadata, features,
    splits information, and usage examples. It automatically detects splits and
    sample counts from the local directory structure, then pushes the card to
    the specified Hugging Face repository.

    Args:
        repo_id (str): The Hugging Face repository ID where the dataset card will be pushed.
        infos (Infos): Dataset metadata,
            including legal information like license.
        local_dir (Union[str, Path]): Path to the local directory containing the
            dataset files, expected to have a 'data' subdirectory with split folders.
        viewer (Optional[bool]): Unused parameter for viewer configuration.
        pretty_name (Optional[str]): A human-readable name for the dataset to
            display in the card.
        dataset_long_description (Optional[str]): A detailed description of the
            dataset to include in the card.
        illustration_urls (Optional[list[str]]): List of URLs to images that
            illustrate the dataset, displayed in the card.
        arxiv_paper_urls (Optional[list[str]]): List of arXiv URLs for papers
            related to the dataset, included as sources.

    Returns:
        None: This function does not return a value; it pushes the dataset card
            directly to Hugging Face Hub.
    """
    infos_dict = infos.model_dump(exclude_none=True)
    dataset_card_str = """---
task_categories:
- graph-ml
tags:
- physics learning
- geometry learning
---
"""
    local_folder = Path(local_dir)
    split_names = [p.name for p in (local_folder / "data").iterdir() if p.is_dir()]

    nbe_samples = {}
    num_bytes = {}
    size_bytes = 0
    for sn in split_names:
        nbe_samples[sn] = sum(
            1
            for p in (local_folder / "data" / f"{sn}").iterdir()
            if p.is_dir() and p.name.startswith("sample_")
        )
        num_bytes[sn] = sum(
            f.stat().st_size
            for f in (local_folder / "data" / f"{sn}").rglob("*")
            if f.is_file()
        )
        size_bytes += num_bytes[sn]

    lines = dataset_card_str.splitlines()
    lines = [s for s in lines if not s.startswith("license")]

    indices = [i for i, line in enumerate(lines) if line.strip() == "---"]

    assert len(indices) >= 2, (
        "Cannot find two instances of '---', you should try to update a correct dataset_card."
    )
    lines = lines[: indices[1] + 1]

    count = 6
    lines.insert(count, f"license: {infos.license}")
    count += 1
    lines.insert(count, "viewer: false")
    count += 1
    if pretty_name:
        lines.insert(count, f"pretty_name: {pretty_name}")
        count += 1

    lines.insert(count, "dataset_info:")
    count += 1
    lines.insert(count, "  splits:")
    count += 1
    for sn in split_names:
        lines.insert(count, f"    - name: {sn}")
        count += 1
        lines.insert(count, f"      num_bytes: {num_bytes[sn]}")
        count += 1
        lines.insert(count, f"      num_examples: {nbe_samples[sn]}")
        count += 1
    lines.insert(count, f"  download_size: {size_bytes}")
    count += 1
    lines.insert(count, f"  dataset_size: {size_bytes}")
    count += 1
    lines.insert(count, "configs:")
    count += 1
    lines.insert(count, "- config_name: default")
    count += 1
    lines.insert(count, "  data_files:")
    count += 1
    for sn in split_names:
        lines.insert(count, f"  - split: {sn}")
        count += 1
        lines.insert(count, f"    path: data/{sn}/*")
        count += 1

    str__ = "\n".join(lines) + "\n"

    if illustration_urls:
        str__ += "<p align='center'>\n"
        for url in illustration_urls:
            str__ += f"<img src='{url}' alt='{url}' width='1000'/>\n"
        str__ += "</p>\n\n"

    str__ += (
        f"```yaml\n{yaml.dump(infos_dict, sort_keys=False, allow_unicode=True)}\n```"
    )

    str__ += """
This dataset was generated with [`plaid`](https://plaid-lib.readthedocs.io/), we refer to this documentation for additional details on how to extract data from `plaid_sample` objects.

The simplest way to use this dataset is to first download it:
```python
from plaid.storage import download_from_hub

repo_id = "channel/dataset"
local_folder = "downloaded_dataset"

download_from_hub(repo_id, local_folder)
```

Then, to iterate over the dataset and instantiate samples:
```python
from plaid.storage import init_from_disk

local_folder = "downloaded_dataset"
split_name = "train"

datasetdict, converterdict = init_from_disk(local_folder)

dataset = datasetdict[split]
converter = converterdict[split]

for i in range(len(dataset)):
    plaid_sample = converter.to_plaid(dataset, i)
```

It is possible to stream the data directly:
```python
from plaid.storage import init_streaming_from_hub

repo_id = "channel/dataset"

datasetdict, converterdict = init_streaming_from_hub(repo_id)

dataset = datasetdict[split]
converter = converterdict[split]

for sample_raw in dataset:
    plaid_sample = converter.sample_to_plaid(sample_raw)
```

Sample features can then be retrieved as follows:
```python
from plaid.storage import load_problem_definitions_from_disk
local_folder = "downloaded_dataset"
pb_defs = load_problem_definitions_from_disk(local_folder)

# or
from plaid.storage import load_problem_definitions_from_hub
repo_id = "channel/dataset"
pb_defs = load_problem_definitions_from_hub(repo_id)


pb_def = next(iter(pb_defs.values()))

plaid_sample = ... # use a method from above to instantiate a plaid sample

for t in plaid_sample.get_all_time_values():
    for path in pb_def.input_features:
        feature = plaid_sample.get_feature_by_path(path=path, time=t)
        ...
    for path in pb_def.output_features:
        feature = plaid_sample.get_feature_by_path(path=path, time=t)
        ...
```
"""

    if dataset_long_description:
        str__ += f"""
### Dataset Description
{dataset_long_description}
"""

    if arxiv_paper_urls:
        str__ += """
### Dataset Sources

- **Papers:**
"""
        for url in arxiv_paper_urls:
            str__ += f"   - [arxiv]({url})\n"

    dataset_card = DatasetCard(str__)
    dataset_card.push_to_hub(repo_id)
