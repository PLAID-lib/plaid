"""PLAID storage writer module.

This module provides high-level functions for saving PLAID datasets to local disk and pushing
them to Hugging Face Hub. It supports multiple storage backends including CGNS, HF Datasets,
and Zarr, abstracting the backend-specific implementations.

Key features:
- Unified interface for saving datasets across different backends
- Automatic preprocessing and schema extraction
- Metadata and problem definition handling
- Hub integration with dataset cards and metadata
"""

import logging
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import Any

from plaid.storage.common.writer import (
    check_problem_definitions,
    check_split_name,
    find_stale_files_on_hub,
    prepare_folder,
    push_infos_to_hub,
    push_local_metadata_to_hub,
    push_local_problem_definitions_to_hub,
    remove_on_failure,
    save_infos_to_disk,
    save_metadata_to_disk,
    save_problem_definitions_to_disk,
)
from plaid.storage.registry import available_backends, get_backend

from ..containers.sample import Sample
from ..infos import FORMAT_VERSION, Infos
from .callbacks import SampleCallback
from .common.preprocessor import preprocess, uses_new_format
from .common.reader import (
    load_infos_from_disk,
)

logger = logging.getLogger(__name__)


def _split_list(lst: list, n_splits: int) -> list[list]:
    """Split a list into n nearly-equal chunks."""
    if n_splits <= 1:
        return [lst]
    n = len(lst)
    k, m = divmod(n, n_splits)
    return [
        lst[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n_splits)
    ]


class _SampleFuncGenerator:
    """Picklable generator callable that wraps a user-provided sample function.

    This class turns a simple ``sample_constructor(id) -> Sample`` into a generator
    compatible with the backend ``generate_to_disk`` interface.  It is defined
    at module level so that ``multiprocessing`` can pickle it.
    """

    def __init__(self, sample_constructor: Callable[[Any], Sample]) -> None:
        self._func = sample_constructor

    def __call__(
        self,
        shards_ids: list[list] | None = None,
    ) -> Generator[Sample, None, None]:
        if shards_ids is None:
            shards_ids = [[]]
        for shard in shards_ids:
            for id_ in shard:
                yield self._func(id_)


def _build_gen_kwargs(
    ids: Mapping[str, Any],
    num_proc: int,
) -> dict[str, dict[str, Any]]:
    """Build ``gen_kwargs`` by sharding the ids for each split.

    Returns:
    -------
    gen_kwargs : dict
        Per-split kwargs with ``shards_ids`` containing the shard lists.
    """
    gen_kwargs: dict[str, dict[str, Any]] = {}

    for split_name, split_ids in ids.items():
        n_shards = min(max(1, num_proc), max(1, len(split_ids)))
        gen_kwargs[split_name] = {"shards_ids": _split_list(list(split_ids), n_shards)}

    return gen_kwargs


def save_to_disk(
    output_folder: str | Path,
    sample_constructor: Callable[[Any], Sample],
    ids: Mapping[str, Any],
    infos: Infos | None = None,
    backend: str = "hf_datasets",
    pb_defs: object = None,
    num_proc: int = 1,
    verbose: bool = False,
    overwrite: bool = False,
    sample_callback: SampleCallback | None = None,
    worker_initializer: Callable[[], None] | None = None,
) -> None:
    """Save a PLAID dataset to local disk using the specified backend.

    This function preprocesses the dataset, extracts schemas, and saves
    the dataset to disk using the chosen backend.  It also saves metadata, infos,
    and problem definitions.

    The user provides a simple function ``sample_constructor`` that takes a single
    identifier and returns a :class:`~plaid.Sample`, together with a dictionary
    ``ids`` mapping split names to sliceable sequences of identifiers.
    PLAID handles iteration, generator creation, and parallel sharding
    internally.

    Example::

        from plaid import Sample
        from plaid.storage import save_to_disk

        def sample_constructor(file_path):
            sample = Sample()
            sample.add_tree(load_my_data(file_path))
            return sample

        # When ``num_proc > 1`` protect the call with the standard main guard
        # (see the ``num_proc`` note below).
        if __name__ == "__main__":
            save_to_disk(
                "output/",
                sample_constructor=sample_constructor,
                ids={
                    "train": train_file_paths,
                    "test":  test_file_paths,
                },
                infos=Infos(
                    owner="owner",
                    license="license",
                ),
                num_proc=6,
            )

    Args:
        output_folder: Path to the output directory where the dataset will be saved.
        sample_constructor: A callable that takes a single identifier (of any type)
            and returns a :class:`~plaid.Sample`.
        ids: Dictionary mapping split names (e.g. ``"train"``, ``"test"``) to
            sliceable sequences of sample identifiers.  Each sequence must
            support ``__getitem__`` and ``__len__`` (list, tuple, numpy array,
            …).  The identifiers can be of any type: integers, file paths,
            strings, tuples, etc.  Only the ``'cgns'`` backend accepts empty
            splits.  Split names can only have letters, digits and underscores, or
            several such words separated by single dots.
        backend: Storage backend to use (``'cgns'``, ``'hf_datasets'``, or
            ``'zarr'``).
        infos: Dataset information to save with the dataset. If ``None``, a
            placeholder :class:`~plaid.Infos` is created with
            ``owner="unknown", license="unknown"``.
        pb_defs: Optional mapping from problem definition identifiers to definitions.
        num_proc: Number of processes to use for parallel writing.  When
            ``num_proc > 1`` PLAID automatically shards the identifier
            sequences and distributes work across workers.  Under the ``spawn``
            start method (default on macOS/Windows), the call must be protected
            by the standard main guard (``if __name__ == "__main__":``),
            otherwise it re-executes on worker import and recursively spawns
            processes.
        verbose: If True, enables verbose output during processing.
        overwrite: If True, replaces an existing output directory. The new dataset is
            first written next to it, so both need disk space, and the existing one
            is left untouched if writing fails. Without existing dataset, what was
            written is removed if writing fails.
        sample_callback: Optional callback, available for the ``'cgns'`` backend,
            invoked with the written sample and its context. In parallel mode,
            it must be picklable and process-safe. When an existing dataset is
            overwritten, the sample path is temporary, see
            :class:`~plaid.storage.callbacks.SampleCallbackContext`.
        worker_initializer: Optional callable executed once when each worker
            process starts. It must be picklable when using the ``spawn`` start
            method, and always with the ``'hf_datasets'`` backend.

    Raises:
        ValueError: If ``backend`` is unknown, if a split name or the name of a node is
            invalid, if a split is empty and the backend does not support it, or if
            ``output_folder`` is not empty and ``overwrite`` is False.
        TypeError: If the identifiers of a split are not a sliceable sequence.
        NotImplementedError: If ``sample_callback`` is used without the ``'cgns'``
            backend.
    """
    if backend not in available_backends():
        raise ValueError(
            f"backend {backend!r} not among available ones: {available_backends()}"
        )
    # ---- validate the (optional) per-sample output hook ----------------------
    if sample_callback is not None and backend != "cgns":
        raise NotImplementedError(
            f"sample_callback is currently only supported for the 'cgns' "
            f"backend, got '{backend}'."
        )
    if pb_defs is not None:
        check_problem_definitions(pb_defs)
    # ---- validate ids: must be sliceable sequences ---------------------------
    for split_name, split_ids in ids.items():
        check_split_name(split_name)
        if not (hasattr(split_ids, "__getitem__") and hasattr(split_ids, "__len__")):
            raise TypeError(
                f"ids for split '{split_name}' must be a sliceable sequence "
                f"(with __getitem__ and __len__), got {type(split_ids).__name__}. "
                f"Use a list, tuple, or numpy array of sample identifiers."
            )
        if len(split_ids) == 0 and backend != "cgns":
            raise ValueError(
                f"split '{split_name}' is empty, which the '{backend}' backend does "
                f"not support. Remove it from `ids` or use the 'cgns' backend."
            )

    # ---- build generators from sample_constructor -----------------------------------
    generators: dict[str, Callable[..., Generator[Sample, None, None]]] = {}
    for split_name in ids:
        generators[split_name] = _SampleFuncGenerator(sample_constructor)

    # ---- auto-shard when running in parallel ---------------------------------
    gen_kwargs: dict[str, dict[str, Any]] | None = None
    if num_proc > 1:
        gen_kwargs = _build_gen_kwargs(ids, num_proc)
    else:
        # For sequential execution, wrap ids into a single shard so the
        # generator receives them via shards_ids
        gen_kwargs = {
            split_name: {"shards_ids": [list(split_ids)]}
            for split_name, split_ids in ids.items()
        }

    with (
        prepare_folder(Path(output_folder), overwrite) as folder,
        remove_on_failure(folder),
    ):
        # CGNS stores each sample as a complete CGNS tree. It does not need the
        # constant/variable split used by columnar backends, so avoid the expensive
        # preprocessing pass that flattens every generated tree and detects constant
        # leaves.  Sample counts can be derived directly from the declared ids.
        if backend == "cgns":
            variable_schema = None
            new_format = False  # plain CGNS files, whatever the version of plaid
            num_samples = {
                split_name: len(split_ids) for split_name, split_ids in ids.items()
            }
        else:
            (
                flat_cst,
                variable_schema,
                constant_schema,
                num_samples,
                cgns_types,
                traits,
            ) = preprocess(
                generators,
                gen_kwargs=gen_kwargs,
                num_proc=num_proc,
                verbose=verbose,
                worker_initializer=worker_initializer,
            )
            new_format = uses_new_format(backend, traits, variable_schema, flat_cst)
            save_metadata_to_disk(
                folder, flat_cst, variable_schema, constant_schema, cgns_types
            )

        # Inject the actual on-disk storage backend, format and sample counts so the
        # written ``infos.yaml`` always reflects how the dataset was saved,
        # overriding any inherited values from the input ``infos``.
        if infos is None:
            infos = Infos(
                owner="unknown",
                license="unknown",
            )
        infos_data = infos.model_dump(exclude_none=True)
        infos_data["num_samples"] = num_samples
        infos_data["format_version"] = FORMAT_VERSION if new_format else None
        infos_data["storage_backend"] = backend
        infos = Infos.validate_persisted(infos_data)

        if pb_defs is not None:
            save_problem_definitions_to_disk(folder, pb_defs)

        backend_kwargs: dict[str, Any] = {}
        if sample_callback is not None:
            backend_kwargs["sample_callback"] = sample_callback

        backend_spec = get_backend(backend)
        backend_spec.generate_to_disk(
            folder,
            generators,
            variable_schema,
            gen_kwargs=gen_kwargs,
            num_proc=num_proc,
            verbose=verbose,
            worker_initializer=worker_initializer,
            **backend_kwargs,
        )

        # Last, since a dataset without ``infos.yaml`` is refused as incomplete.
        save_infos_to_disk(folder, infos)


# ---------------------------------------------------------------------------
# Hub push
# ---------------------------------------------------------------------------


def push_to_hub(
    repo_id: str,
    local_dir: str | Path,
    num_workers: int = 1,
    viewer: bool = False,
    pretty_name: str | None = None,
    dataset_long_description: str | None = None,
    illustration_urls: list[str] | None = None,
    arxiv_paper_urls: list[str] | None = None,
    delete_stale: bool = False,
) -> None:
    """Push a local PLAID dataset to Hugging Face Hub.

    This function uploads a previously saved dataset from local disk to Hugging Face Hub,
    including data, metadata, infos, and problem definitions. It automatically detects the
    backend used for saving and configures the dataset card.

    With the ``'cgns'`` and ``'zarr'`` backends, large datasets are uploaded in several
    commits, and calling this function again resumes an interrupted upload.

    Args:
        repo_id: Hugging Face repository ID (e.g., 'username/dataset-name').
        local_dir: Local directory containing the saved dataset.
        num_workers: Number of processes for the upload with the ``'hf_datasets'``
            backend. No effect with the ``'cgns'`` and ``'zarr'`` ones, for which
            ``huggingface_hub`` manages the parallelism.
        viewer: If True, enables dataset viewer on Hub.
        pretty_name: Optional pretty name for the dataset.
        dataset_long_description: Optional detailed description.
        illustration_urls: Optional list of illustration URLs.
        arxiv_paper_urls: Optional list of arXiv paper URLs.
        delete_stale: If True, deletes from the repository the samples that
            ``local_dir`` does not have, including those of removed splits, and the
            other files of the pushed samples. If False, these samples are kept with a
            warning, and a push that would mix old and new files in a sample is
            refused. Only sample files under ``data/`` are deleted,
            after the upload of the new ones. The ``'hf_datasets'`` backend
            always replaces the shards of the pushed splits, and needs this option to
            push a dataset without a split of the repository.

    Raises:
        ValueError: If a split name is invalid, see :func:`save_to_disk`, if
            ``local_dir`` is a partial copy of its dataset and ``delete_stale`` is
            True, if a pushed sample has other files in the repository and
            ``delete_stale`` is False, or if the ``'hf_datasets'`` backend would delete
            something else than shards to replace. Nothing is uploaded in these cases.
    """
    infos = load_infos_from_disk(local_dir)

    backend = infos.storage_backend
    if backend is None:
        raise ValueError("Missing 'storage_backend' in persisted infos")

    for split_name in infos.num_samples or {}:
        check_split_name(split_name)

    backend_spec = get_backend(backend)
    # Before the upload, to change nothing on the Hub when it raises.
    stale_files = find_stale_files_on_hub(repo_id, local_dir, infos, delete_stale)
    backend_spec.push_local_to_hub(repo_id, local_dir, num_workers=num_workers)
    backend_spec.configure_dataset_card(
        repo_id,
        infos,
        local_dir,
        # variable_schema,
        viewer,
        pretty_name,
        dataset_long_description,
        illustration_urls,
        arxiv_paper_urls,
    )

    if backend != "cgns":
        push_local_metadata_to_hub(repo_id, local_dir)

    push_infos_to_hub(repo_id, infos, stale_files)

    push_local_problem_definitions_to_hub(repo_id, local_dir)
