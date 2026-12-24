"""PLAID storage reader module.

This module provides high-level functions for loading PLAID datasets from local disk or
Hugging Face Hub. It supports multiple storage backends including CGNS, HF Datasets,
and Zarr, providing a unified interface for data access and conversion.

Key features:
- Unified interface for loading datasets across different backends
- Local disk and streaming Hub access
- Automatic backend detection and converter creation
- Sample conversion between storage formats and PLAID objects
"""

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from plaid.storage.common.bridge import (
    plaid_to_sample_dict,
    to_plaid_sample,
    to_sample_dict,
)
from plaid.storage.common.reader import (
    load_infos_from_disk,
    load_infos_from_hub,
    load_metadata_from_disk,
    load_metadata_from_hub,
    load_problem_definitions_from_hub,
)
from plaid.storage.common.writer import (
    prepare_folder,
    save_infos_to_disk,
    save_metadata_to_disk,
    save_problem_definitions_to_disk,
)
from plaid.storage.registry import get_backend
from plaid.utils.cgns_helper import update_features_for_CGNS_compatibility

from ..containers.sample import Sample


class Converter:
    """Converter class for transforming samples between storage and PLAID formats.

    This class provides methods to convert samples between backend-specific storage formats
    and PLAID Sample objects. It handles the schema transformations and metadata required
    for proper data conversion.
    """

    def __init__(
        self,
        backend: str,
        flat_cst: Any,
        cgns_types: Any,
        variable_features: Any,
        constant_features: Any,
        num_samples: Any,
        variable_schema: dict[str, Any] | None = None,
        streamed_features: list[str] | None = None,
    ) -> None:
        """Initialize a :class:`Converter`.

        Args:
            backend: The storage backend ('hf_datasets', 'zarr', or 'cgns').
            flat_cst: Flattened constants for the dataset.
            cgns_types: CGNS type information.
            variable_features: Set of variable feature names.
            constant_features: Set of constant feature names.
            num_samples: Mapping providing the number of samples for each split.
            variable_schema: Types of the variable features, used to restore the dtype
                of samples given as Python lists.
            streamed_features: Features of the samples given to :meth:`sample_to_dict`
                and :meth:`sample_to_plaid`, with the nodes and times needed to rebuild
                them. If None, these samples must have all the features.
        """
        self.backend = backend
        self.backend_spec = get_backend(backend)
        self.flat_cst = flat_cst
        self.cgns_types = cgns_types
        self.variable_features = set(variable_features)
        self.constant_features = set(constant_features)
        self.num_samples = num_samples
        self.variable_schema = variable_schema or {}
        self.streamed_features = streamed_features

    def to_dict(
        self,
        dataset: Any,
        idx: int,
        features: list[str] | None = None,
        indexers: dict[str, Any] | None = None,
    ) -> dict[float, dict[str, Any]]:
        """Convert a dataset sample to dictionary format.

        Args:
            dataset: The dataset object containing the sample.
            idx: Index of the sample to convert.
            features: Optional list of feature names to include from the variable fields.
                If None, all variable features available for the backend are included.
            indexers: Optional mapping ``feature_path -> indexer`` used to extract only
                selected indices inside variable features, along the last axis of the
                feature at each time.

        Returns:
            dict: Sample data in dictionary format.

        Raises:
            ValueError: If called with CGNS backend.
        """
        if self.backend_spec.to_var_sample_dict is None:  # pragma: no cover
            raise ValueError(
                f"Converter.to_dict not available for {self.backend} backend"
            )

        if features:
            features = update_features_for_CGNS_compatibility(
                features,
                self.constant_features,
                self.variable_features,
            )
            req_var_feat = [f for f in features if f in self.variable_features]
        else:
            req_var_feat = None

        if indexers is not None:
            unknown = set(indexers.keys()) - self.variable_features
            if unknown:
                raise KeyError(
                    f"Indexers contain unknown variable features: {sorted(unknown)}"
                )
            if req_var_feat is not None:
                not_requested = set(indexers.keys()) - set(req_var_feat)
                if not_requested:
                    raise KeyError(
                        "Indexers contain features not present in requested variable "
                        f"features: {sorted(not_requested)}"
                    )

        # Only features stored as a single block can be indexed while reading:
        # the others hold several times and are indexed after the time slicing.
        single_block, per_time = {}, {}
        for feat, indexer in (indexers or {}).items():
            times = self.flat_cst.get(f"{feat}_times")
            is_single = times is not None and np.all(times[2::3] == -1)
            (single_block if is_single else per_time)[feat] = indexer

        var_sample_dict = self.backend_spec.to_var_sample_dict(
            dataset, idx, features=req_var_feat, indexers=single_block
        )
        return to_sample_dict(
            var_sample_dict, self.flat_cst, self.cgns_types, features, per_time
        )

    def to_plaid(
        self,
        dataset: Any,
        idx: int,
        features: list[str] | None = None,
        indexers: dict[str, Any] | None = None,
    ) -> Sample:
        """Convert a dataset sample to PLAID Sample object.

        Args:
            dataset: The dataset object containing the sample.
            idx: Index of the sample to convert.
            features: Optional list of feature names to include from the variable fields.
                If None, all variable features available for the backend are included.
                Features are retreated based on self.constant_features and self.variable_features to satisfy the CGNS conventions.
            indexers: Optional mapping ``feature_path -> indexer`` used to extract only
                selected indices inside variable features.

        Returns:
            Sample: A PLAID Sample object.
        """
        # Note: we deliberately do NOT call
        # ``update_features_for_CGNS_compatibility`` here. ``to_dict`` runs it
        # once for non-CGNS backends, and the CGNS branch ignores ``features``
        # entirely. Calling the helper twice used to break feature filtering
        # because its missing-key check only validates the *input* list while
        # the helper itself appends auxiliary paths (parent FlowSolution,
        # ``GridLocation``, ``Base_times``, ``ZoneType``, ...) that may not
        # be declared in ``constant_features`` / ``variable_features``. On
        # the second call those additions look "missing" and the helper
        # raises ``KeyError("Missing features in dataset/converter: ...")``.
        if self.backend != "cgns":
            sample_dict = self.to_dict(dataset, idx, features, indexers=indexers)
            return to_plaid_sample(sample_dict, self.cgns_types)
        return dataset[idx]

    def sample_to_dict(self, sample: Any) -> dict[float, dict[str, Any]]:
        """Convert a PLAID Sample to dictionary format.

        Args:
            sample: The PLAID Sample object to convert.

        Returns:
            dict: Sample data in dictionary format.

        Raises:
            ValueError: If called with CGNS backend.
        """
        if self.backend_spec.sample_to_var_sample_dict is None:  # pragma: no cover
            raise ValueError(
                f"Converter.sample_to_var_sample_dict not available for {self.backend} backend"
            )
        var_sample_dict = self.backend_spec.sample_to_var_sample_dict(sample)
        for feat, value in var_sample_dict.items():
            dtype = self.variable_schema.get(feat, {}).get("dtype")
            if value is not None and dtype not in (None, "string"):
                var_sample_dict[feat] = value.astype(dtype, copy=False)
        return to_sample_dict(
            var_sample_dict, self.flat_cst, self.cgns_types, self.streamed_features
        )

    def sample_to_plaid(self, sample: Any) -> Sample:
        """Convert a sample to PLAID format (identity function for most backends).

        Args:
            sample: The sample object to convert.

        Returns:
            Sample: A PLAID Sample object.
        """
        if self.backend != "cgns":
            sample_dict = self.sample_to_dict(sample)
            return to_plaid_sample(sample_dict, self.cgns_types)
        return sample

    def plaid_to_dict(self, plaid_sample: Sample) -> dict[str, Any]:
        """Convert a PLAID Sample to dictionary format for storage.

        Args:
            plaid_sample: The PLAID Sample object to convert.

        Returns:
            dict: Sample data in dictionary format suitable for storage.
        """
        return plaid_to_sample_dict(
            plaid_sample,
            self.variable_features,
            self.constant_features,
        )

    def __repr__(self) -> str:
        """String representation of the Converter.

        Returns:
            str: String representation including the backend.
        """
        return f"Converter(backend={self.backend})"


def init_from_disk(
    local_dir: Path | str, splits: list[str] | None = None
) -> tuple[dict[str, Any], dict[str, Converter]]:
    """Initialize dataset and converters from local disk.

    This function loads a previously saved PLAID dataset from local disk, automatically
    detecting the backend and creating appropriate converters for sample transformation.

    Args:
        local_dir: Path to the local directory containing the saved dataset.
        splits: Optional list of split names to load converters for. If None, converters
            are created for all splits present in the dataset.

    Returns:
        tuple: A tuple containing (datasetdict, converterdict) where datasetdict maps
            split names to dataset objects and converterdict maps split names to Converter objects.

    Raises:
        FileNotFoundError: If ``infos.yaml`` is missing, as in a dataset whose writing was
            interrupted.
        KeyError: If a split is not declared in ``infos.yaml``, as when adding it was
            interrupted. The other ones can be loaded with ``splits``.
    """
    infos = load_infos_from_disk(local_dir)

    backend = infos.storage_backend
    assert backend is not None  # required in persisted infos
    num_samples = infos.num_samples

    datasetdict = get_backend(backend).init_from_disk(path=local_dir)
    # Some backends list the splits in the order of the disk.
    for split in num_samples:
        if split in datasetdict:
            datasetdict[split] = datasetdict.pop(split)

    if splits is None:
        splits = list(datasetdict.keys())
    undeclared = [str(s) for s in splits if str(s) not in num_samples]
    if undeclared:
        raise KeyError(
            f"splits {undeclared} are not declared in {Path(local_dir) / 'infos.yaml'}, "
            f"they may be incomplete. Declared splits: {list(num_samples)}"
        )

    if backend == "cgns":
        # CGNS samples are self-contained: no derived metadata is written or
        # consumed for this backend.
        flat_cst = {str(s): {} for s in splits}
        variable_schema = {}
        constant_schema = {str(s): {} for s in splits}
        cgns_types = {}
    else:
        flat_cst, variable_schema, constant_schema, cgns_types = (
            load_metadata_from_disk(local_dir)
        )

    converterdict = {}
    for split in splits:
        converterdict[split] = Converter(
            backend,
            flat_cst[str(split)],
            cgns_types,
            list(variable_schema.keys()),
            list(constant_schema[str(split)].keys()),
            num_samples[str(split)],
            variable_schema,
        )
    return datasetdict, converterdict


def download_from_hub(
    repo_id: str,
    local_dir: str | Path,
    split_ids: dict[str, Iterable[int]] | None = None,
    features: list[str] | None = None,
    overwrite: bool = False,
) -> None:
    """Download a PLAID dataset from Hugging Face Hub to local disk.

    This function downloads a dataset from Hugging Face Hub, including data, metadata,
    infos, and problem definitions, saving everything to local disk.

    Args:
        repo_id: Hugging Face repository ID (e.g., 'username/dataset-name').
        local_dir: Local directory path where the dataset will be downloaded.
        split_ids: Optional dictionary mapping split names to iterables of sample IDs to download.
        features: Optional list of features to download, used by the ``zarr`` backend.
            The nodes and times needed to rebuild samples are added. Pass the same
            list to :meth:`Converter.to_plaid` to read the samples.
        overwrite: If True, replaces an existing local directory once the download is
            complete: both need disk space meanwhile. A failed download leaves the
            existing one untouched.
    """
    infos = load_infos_from_hub(repo_id)
    pb_defs = load_problem_definitions_from_hub(repo_id)

    backend = infos.storage_backend

    if backend is None:
        raise ValueError("Could not determine backend from info.")

    backend_spec = get_backend(backend)
    with prepare_folder(Path(local_dir).expanduser(), overwrite) as folder:
        backend_spec.download_from_hub(repo_id, folder, split_ids, features)

        if backend != "cgns":
            save_metadata_to_disk(folder, *load_metadata_from_hub(repo_id))
        if pb_defs is not None:
            save_problem_definitions_to_disk(folder, pb_defs)
        # Last, since a dataset without ``infos.yaml`` is refused as incomplete.
        save_infos_to_disk(folder, infos)


def init_streaming_from_hub(
    repo_id: str,
    split_ids: dict[str, Iterable[int]] | None = None,
    features: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, "Converter"]]:  # pragma: no cover
    """Initialize streaming datasets from Hugging Face Hub.

    This function creates streaming dataset objects from a Hugging Face Hub repository,
    along with converters for sample transformation.

    Args:
        repo_id: Hugging Face repository ID (e.g., 'username/dataset-name').
        split_ids: Optional dictionary mapping split names to iterables of sample IDs to stream.
        features: Optional list of features to stream, used by the ``zarr`` and
            ``hf_datasets`` backends. The nodes and times needed to rebuild samples are
            added. The converters rebuild samples with these features only.

    Returns:
        tuple: A tuple containing (datasetdict, converterdict) where datasetdict maps
            split names to streaming dataset objects and converterdict maps split names to Converter objects.

    Raises:
        KeyError: If a feature is not in the dataset.
    """
    infos = load_infos_from_hub(repo_id)

    backend = infos.storage_backend
    assert backend is not None  # required in persisted infos
    num_samples = infos.num_samples

    streamed_features = None
    if backend == "cgns":
        # As in ``init_from_disk``: no metadata is published for this backend.
        flat_cst = constant_schema = defaultdict(dict)
        variable_schema = cgns_types = {}
    else:
        flat_cst, variable_schema, constant_schema, cgns_types = load_metadata_from_hub(
            repo_id
        )
        if features is not None:
            constant_features = {f for cst in constant_schema.values() for f in cst}
            streamed_features = update_features_for_CGNS_compatibility(
                features, constant_features, variable_schema
            )
            features = sorted(variable_schema.keys() & set(streamed_features))
            if not features:
                # No variable is requested, but rows without any column are lost.
                features = [f for f in variable_schema if f.endswith("_times")][:1]
                features = features or list(variable_schema)[:1]

    datasetdict = get_backend(backend).init_datasetdict_streaming_from_hub(
        repo_id, split_ids, features
    )

    converterdict = {}
    for split in datasetdict:
        converterdict[split] = Converter(
            backend,
            flat_cst[str(split)],
            cgns_types,
            list(variable_schema.keys()),
            list(constant_schema[str(split)].keys()),
            num_samples[str(split)],
            variable_schema,
            streamed_features,
        )

    return datasetdict, converterdict
