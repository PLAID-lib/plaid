"""CLI tool to validate integrity of a PLAID dataset stored on disk."""

import argparse
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import CGNS.PAT.cgnsutils as CGU
import numpy as np
from tqdm import tqdm

from plaid.constants import CGNS_FIELD_LOCATIONS
from plaid.infos import Infos
from plaid.storage import init_from_disk
from plaid.storage.common.reader import (
    load_metadata_from_disk,
    load_problem_definitions_from_disk,
)


def load_infos_from_disk(path: Path) -> Infos:
    """Load infos for checker diagnostics without persisted-field enforcement."""
    return Infos.from_path(path, require_persisted=False)


@dataclass
class CheckMessage:
    """One integrity check message.

    Args:
        severity: Message severity (`error`, `warning`, or `info`).
        code: Stable message code identifier.
        location: Path-like location string related to the issue.
        message: Human-readable message.
    """

    severity: str
    code: str
    location: str
    message: str


@dataclass
class CheckReport:
    """Container for check results and summary helpers.

    Args:
        messages: Integrity check messages collected during validation.
    """

    messages: list[CheckMessage]

    def add(self, severity: str, code: str, location: str, message: str) -> None:
        """Append a new message to the report.

        Args:
            severity: Message severity (`error`, `warning`, or `info`).
            code: Stable message code identifier.
            location: Path-like location string related to the issue.
            message: Human-readable message.
        """
        self.messages.append(
            CheckMessage(
                severity=severity,
                code=code,
                location=location,
                message=message,
            )
        )

    def counts(self) -> dict[str, int]:
        """Return counts by severity.

        Returns:
            Mapping from severity names to message counts.
        """
        return {
            "error": sum(msg.severity == "error" for msg in self.messages),
            "warning": sum(msg.severity == "warning" for msg in self.messages),
            "info": sum(msg.severity == "info" for msg in self.messages),
        }

    def has_errors(self) -> bool:
        """Return whether at least one error was reported.

        Returns:
            True when the report contains one or more error messages.
        """
        return any(msg.severity == "error" for msg in self.messages)

    def has_warnings(self) -> bool:
        """Return whether at least one warning was reported.

        Returns:
            True when the report contains one or more warning messages.
        """
        return any(msg.severity == "warning" for msg in self.messages)

    def to_json(self) -> str:
        """Serialize report to JSON string.

        Returns:
            JSON string containing severity counts and message details.
        """
        payload = {
            "counts": self.counts(),
            "messages": [asdict(msg) for msg in self.messages],
        }
        return json.dumps(payload, indent=2)


def _check_required_layout(
    path: Path, report: CheckReport, backend: str | None = None
) -> None:
    """Validate that the dataset directory has the required PLAID layout.

    Args:
        path: Dataset directory to inspect.
        report: Report updated with missing path errors.
        backend: Storage backend identifier. The CGNS backend stores
            self-contained samples and intentionally omits the derived
            ``constants/``, ``variable_schema.yaml`` and ``cgns_types.yaml``
            metadata produced by other backends.

    Returns:
        None.
    """
    required_paths = ["infos.yaml", "data"]
    if backend != "cgns":
        required_paths += [
            "variable_schema.yaml",
            "cgns_types.yaml",
            "constants",
        ]
    for rel in required_paths:
        p = path / rel
        if not p.exists():
            report.add(
                "error", "MISSING_PATH", rel, f"Missing file/path path: {rel}"
            )  # pragma: no cover


def _check_numeric_content(value: Any) -> str | None:
    """Inspect a feature value for invalid numeric or object content.

    Args:
        value: Feature value to validate.

    Returns:
        Description of the detected issue, or None when the value is valid.
    """
    if value is None:
        return "value is None"
    arr = np.asarray(value)
    if arr.size == 0:
        return "value is empty"
    if np.issubdtype(arr.dtype, np.floating):
        if np.isnan(arr).any():
            return "contains NaN"
        if np.isinf(arr).any():
            return "contains Inf"
    if arr.dtype == object and any(v is None for v in arr.flat):
        return "contains None in object array"
    return None


def _record_invalid_value(
    invalid_values: dict[tuple[str, str, int], list[float]],
    name: str,
    value: Any,
    time: float,
) -> None:
    """Record the time of a value with invalid content.

    Args:
        invalid_values: Times of each invalid value, by name, issue and hash of the
            value. Updated if the value is invalid.
        name: Name of the feature in the report.
        value: Feature value to validate.
        time: Time of the value.
    """
    issue = _check_numeric_content(value)
    if issue is not None:
        key = (name, issue, hash(pickle.dumps(value)))
        invalid_values.setdefault(key, []).append(float(time))


def _check_zarr_chunks(
    sample: dict[str, Any], location: str, report: CheckReport
) -> bool:
    """Report the missing chunks of a stored zarr sample, without reading the others.

    Args:
        sample: Zarr array of each feature.
        location: Location of the sample in the report.
        report: Report updated with an error for each incomplete feature.

    Returns:
        True if no chunk is missing, else the sample cannot be read.
    """
    complete = True
    for feature, array in sample.items():
        # Old versions of plaid did not write the chunks full of zeros
        if not array.attrs.get("plaid_all_chunks"):
            continue
        missing = array.nchunks - array.nchunks_initialized
        if missing > 0:
            complete = False
            report.add(
                "error",
                "MISSING_CHUNK",
                f"{location} {feature}",
                f"{missing} of {array.nchunks} zarr chunks are missing, please copy "
                "or download the dataset again",
            )
    return complete


def _format_missing_split_message(split: object) -> str:
    """Return an actionable message for missing split declarations.

    Args:
        split: Split name/key reported by a low-level ``KeyError``.

    Returns:
        Human-readable explanation suitable for a checker error.
    """
    return (
        f"Split {split!r} exists in the stored dataset or metadata but is missing "
        "from infos.yaml > num_samples. Add this split to num_samples, or remove "
        "the corresponding split data/metadata from the dataset."
    )


def _check_num_samples_declares_splits(
    num_samples: dict[str, Any],
    split_names: set[str],
    report: CheckReport,
) -> None:
    """Validate that ``infos.yaml > num_samples`` declares known disk splits.

    Args:
        num_samples: Mapping loaded from ``infos.yaml``.
        split_names: Split names discovered from storage files/metadata.
        report: Report updated with missing declaration errors.

    Returns:
        None.
    """
    declared_splits = {str(split) for split in num_samples}
    for split in sorted(split_names - declared_splits):
        report.add(
            "error",
            "NUM_SAMPLES_MISSING_SPLIT",
            "infos.yaml",
            _format_missing_split_message(split),
        )


def _discover_split_names_from_disk(
    path: Path,
    backend: str | None,
    flat_cst: dict[str, Any],
    constant_schema: dict[str, Any],
) -> set[str]:
    """Discover split names from files/metadata without building converters.

    Args:
        path: Dataset root.
        backend: Declared storage backend, if valid.
        flat_cst: Flattened constants keyed by split for non-CGNS backends.
        constant_schema: Constant schema keyed by split for non-CGNS backends.

    Returns:
        Split names discovered from the on-disk dataset structure and metadata.
    """
    split_names: set[str] = set()
    data_path = path / "data"
    if data_path.exists():
        if backend in {"zarr", "cgns"}:
            split_names.update(p.name for p in data_path.iterdir() if p.is_dir())
        elif backend == "hf_datasets":
            split_names.update(flat_cst.keys())
            split_names.update(constant_schema.keys())
    if backend != "cgns":
        constants_path = path / "constants"
        if constants_path.exists():
            split_names.update(p.name for p in constants_path.iterdir() if p.is_dir())
        split_names.update(flat_cst.keys())
        split_names.update(constant_schema.keys())
    return {str(split) for split in split_names}


def _is_branch_without_data(sample: Any, path: str, time: float | None = None) -> bool:
    """Return True when `path` points to a branch node with no direct value.

    Args:
        sample: Sample-like object exposing `get_tree()`.
        path: CGNS path to inspect.
        time: Time of the tree to inspect. If None, the default time is used.

    Returns:
        bool: True if node exists, node value is None, and node has children.
    """
    tree = sample.get_tree(time)
    if tree is None:
        return False
    node = CGU.getNodeByPath(tree, path)
    if node is None:
        return False
    if len(node) < 3:
        return False
    return node[1] is None and bool(node[2])


def _is_transposed_zone(value: Any) -> bool:
    """Return True for the value of a structured zone stored transposed.

    Each row of a valid 2D or 3D structured zone holds the numbers of vertices, cells
    (vertices - 1) and boundary vertices (0) along one direction. Once transposed, these
    are rows: a last row of zeros is not a valid direction, so valid zones never match.

    Args:
        value: Value of a ``Zone_t`` node.

    Returns:
        bool: True if the value is only valid once transposed.
    """
    value = np.asarray(value)
    return (
        value.shape in {(3, 2), (3, 3)}
        and not value[2].any()
        and bool(np.all(value[0] == value[1] + 1))
    )


def _check_dropped_features(
    cgns_types: dict[str, str], known_features: set[str], report: CheckReport
) -> None:
    """Warn about names starting with ``Time`` dropped by old versions of plaid.

    ``cgns_types.yaml`` lists every node of the original samples, and the schemas every
    stored one. ``<Base>/Time`` is not stored because it is rebuilt when reading.

    Args:
        cgns_types: CGNS type of each node of the original samples.
        known_features: Paths of the variable and constant features.
        report: Report updated with a warning if nodes are missing.
    """
    dropped = sorted(
        path
        for path in cgns_types
        if "/Time" in path
        and path.split("/")[1] != "Time"
        and path not in known_features
    )
    if dropped:
        report.add(
            "warning",
            "DROPPED_FEATURES",
            "cgns_types.yaml",
            f"Nodes lost when writing with an old version of plaid: {dropped}. "
            "Regenerate the dataset from its source to restore them",
        )


def _progress(
    iterable: Any, *, desc: str, show_progress: bool, total: int | None = None
):
    """Wrap an iterable in a tqdm progress bar when requested.

    Args:
        iterable: Iterable to wrap.
        desc: Progress bar description.
        show_progress: Whether the progress bar is enabled.
        total: Optional total length.

    Returns:
        Iterable, possibly wrapped by :class:`tqdm.tqdm`.
    """
    return tqdm(iterable, desc=desc, total=total, disable=not show_progress)


def _resolve_problem_split_indices(
    split_ids: Any,
    split_len: int,
) -> list[int]:
    """Resolve a problem-definition split declaration into concrete indices.

    Args:
        split_ids: Either the special all-samples marker or an iterable of indices.
        split_len: Number of samples available in the referenced split.

    Returns:
        Concrete sample indices to instantiate.
    """
    if split_ids == "all":
        return list(range(split_len))
    return list(split_ids)


def _check_problem_definition_sample_features(
    *,
    pb_name: str,
    split_dict_name: str,
    split_name: str,
    idx: int,
    dataset: Any,
    converter: Any,
    features: list[str],
    report: CheckReport,
    optional_features: set[str] | None = None,
) -> None:
    """Instantiate and validate one problem-definition sample view.

    The sample is instantiated with the exact feature subset requested by the
    problem definition, then each requested feature is read back to validate
    that the requested feature paths can actually be resolved.

    Numeric content (NaN, Inf, None, empty arrays, ...) is intentionally not
    re-checked here: the per-split loop in :func:`check_dataset` already walks
    every sample's globals and fields and reports such issues with the
    ``INVALID_DATA_VALUE A`` code. Re-checking them in this loop would only
    produce duplicate warnings under a different code/location.

    Args:
        pb_name: Problem-definition name.
        split_dict_name: ``train_split`` or ``test_split``.
        split_name: Dataset split name.
        idx: Sample index.
        dataset: Backend dataset object.
        converter: Storage converter exposing ``to_plaid``.
        features: Feature paths to request and validate.
        report: Report updated with detected errors/warnings.
        optional_features: Feature paths that may be absent from the sample,
            such as outputs hidden from a test split. Present values are still
            validated normally.
    """
    location = f"problem_definitions/{pb_name}/{split_dict_name}/{split_name}[{idx}]"
    optional = optional_features or set()
    try:
        sample = converter.to_plaid(dataset, idx, features=features)
    except Exception as exc:
        report.add(
            "error",
            "PB_DEF_SAMPLE_CONVERSION_ERROR",
            location,
            str(exc),
        )
        return

    for feature in features:
        issue = None
        try:
            if sample.get_feature_by_path(feature) is None:
                # A feature may exist at some times only, and a sample may be empty
                times = sample.get_all_time_values()
                if times and all(
                    sample.get_feature_by_path(feature, time=time) is None
                    for time in times
                ):
                    if feature in optional:
                        continue
                    issue = "feature value is None"
        except Exception as exc:
            issue = str(exc)
        if issue is not None:
            report.add(
                "error",
                "PB_DEF_FEATURE_READ_ERROR",
                f"{location} {feature}",
                issue,
            )


def _check_problem_definition_first_sample_feature_keys(
    *,
    pb_name: str,
    split_dict_name: str,
    split_name: str,
    idx: int,
    dataset: Any,
    converter: Any,
    input_features: list[str],
    output_features: list[str],
    report: CheckReport,
    optional_features: set[str] | None = None,
) -> None:
    """Validate problem-definition feature keys on one representative sample.

    Args:
        pb_name: Problem-definition name.
        split_dict_name: ``train_split`` or ``test_split``.
        split_name: Dataset split name.
        idx: Sample index.
        dataset: Backend dataset object.
        converter: Storage converter exposing ``to_plaid``.
        input_features: Input feature paths.
        output_features: Output feature paths.
        report: Report updated with detected errors/warnings.
        optional_features: Feature paths that may be absent from the sample,
            such as outputs hidden from a test split. Present values are still
            validated normally.
    """
    location = f"problem_definitions/{pb_name}/{split_dict_name}/{split_name}[{idx}]"
    optional = optional_features or set()
    try:
        sample = converter.to_plaid(dataset, idx)
    except Exception as exc:
        report.add(
            "error",
            "PB_DEF_FEATURE_KEY_SAMPLE_CONVERSION_ERROR",
            location,
            str(exc),
        )
        return

    times = sample.get_all_time_values()
    if not times:  # empty sample
        return

    for kind, features in [
        ("INPUT", input_features),
        ("OUTPUT", output_features),
    ]:
        for feature in features:
            try:
                # A feature may exist at some times only
                has_value = any(
                    sample.get_feature_by_path(feature, time=time) is not None
                    for time in times
                )
            except Exception as exc:
                report.add(
                    "error",
                    f"PB_DEF_{kind}_FEATURE_NOT_IN_SAMPLE",
                    f"{location} {feature}",
                    str(exc),
                )
                continue
            if not has_value and feature not in optional:
                report.add(
                    "error",
                    f"PB_DEF_{kind}_FEATURE_NOT_IN_SAMPLE",
                    f"{location} {feature}",
                    "feature value is None",
                )


def compute_checksum(sample: Any) -> str:
    """Compute a SHA-256 checksum for a converted sample representation.

    Args:
        sample: Sample object or dictionary representation to checksum.

    Returns:
        str: Hexadecimal SHA-256 digest of the pickled sample.
    """
    import hashlib

    sha256 = hashlib.sha256()
    sha256.update(pickle.dumps(sample))
    return sha256.hexdigest()


def check_dataset(
    path: Path,
    splits: list[str] | None = None,
    show_progress: bool = True,
    problem_definitions: list[str] | None = None,
) -> CheckReport:
    """Run integrity checks on a local PLAID dataset.

    Algorithm overview:
        1. Validate the required on-disk PLAID layout.
        2. Load infos, metadata, and split-specific dataset/converter objects.
        3. Validate top-level declarations from ``infos.yaml`` (backend, sample counts).
        4. Resolve requested splits and report unknown ones.
        5. For each checked split:
           - verify split-level schema/value consistency,
           - validate sample IDs,
           - verify that no zarr chunk is missing,
           - convert each sample and validate values,
           - compute checksums for duplicate-data detection,
           - build scalar signatures to detect duplicated DOE-like inputs.
        6. Validate optional problem definitions against available features/splits/indices.
        7. Emit an ``OK`` info message when no issue is detected.

    Args:
        path: Dataset directory.
        splits: Optional selected split names.
        show_progress: Whether to display tqdm progress bars for expensive checks.
        problem_definitions: Optional selected problem-definition names. When
            omitted, all discovered problem definitions are checked.

    Returns:
        A populated :class:`CheckReport`.
    """
    report = CheckReport(messages=[])

    # Load infos first so we can branch on the declared backend.
    if not (path / "infos.yaml").exists():
        report.add(
            "error",
            "MISSING_PATH",
            "infos.yaml",
            "Missing file/path path: infos.yaml",
        )
        return report
    try:
        infos = load_infos_from_disk(path / "infos.yaml")
    except Exception as exc:
        report.add("error", "INFOS_READ_ERROR", "infos.yaml", str(exc))
        return report

    declared_backend_for_layout = infos.storage_backend
    if not isinstance(declared_backend_for_layout, str):
        declared_backend_for_layout = None

    # Verify the dataset has the required on-disk files and folders for the
    # detected backend. Later checks rely on these paths being present and
    # readable.
    _check_required_layout(path, report, backend=declared_backend_for_layout)
    if report.has_errors():
        return report  # pragma: no cover

    # Validate top-level dataset declarations from infos.yaml before calling
    # init_from_disk(), because storage initialization indexes num_samples by
    # split and otherwise reports missing entries as opaque KeyError messages.
    declared_backend = infos.storage_backend
    if not isinstance(declared_backend, str):
        report.add(
            "error",
            "BACKEND_MISSING",
            "infos.yaml",
            "Missing or invalid 'storage_backend' in infos.yaml",
        )

    num_samples = infos.num_samples
    if not isinstance(num_samples, dict):
        report.add(
            "error", "NUM_SAMPLES_INVALID", "infos.yaml", "'num_samples' must be a dict"
        )
        num_samples = {}

    # Load metadata when the backend defines it. The CGNS backend stores
    # self-contained samples and intentionally writes no derived metadata.
    if declared_backend_for_layout == "cgns":
        flat_cst: dict = {}
        variable_schema: dict = {}
        constant_schema: dict = {}
        cgns_types: dict = {}
    else:
        try:
            flat_cst, variable_schema, constant_schema, cgns_types = (
                load_metadata_from_disk(path)
            )
        except Exception as exc:
            report.add("error", "METADATA_READ_ERROR", str(path), str(exc))
            return report

    discovered_splits = _discover_split_names_from_disk(
        path,
        declared_backend_for_layout,
        flat_cst,
        constant_schema,
    )
    _check_num_samples_declares_splits(num_samples, discovered_splits, report)
    if report.has_errors():
        return report

    known_features = set(variable_schema).union(*constant_schema.values())
    _check_dropped_features(cgns_types or {}, known_features, report)

    try:
        datasetdict, converterdict = init_from_disk(path)
    except KeyError as exc:
        report.add(
            "error",
            "NUM_SAMPLES_MISSING_SPLIT",
            "infos.yaml",
            _format_missing_split_message(exc.args[0] if exc.args else str(exc)),
        )
        return report
    except Exception as exc:
        report.add("error", "DATASET_INIT_ERROR", str(path), str(exc))
        return report

    # Resolve the user-requested splits against the splits actually available.
    dataset_splits = set(datasetdict.keys())
    target_splits = set(splits) if splits else dataset_splits
    # A split declared with 0 samples may legitimately have no directory.
    empty_splits = {split for split, n in num_samples.items() if n == 0}
    unknown_splits = target_splits - dataset_splits - empty_splits
    for split in sorted(unknown_splits):
        available = " and ".join(f'"{x}"' for x in dataset_splits)
        report.add(
            "error",
            "UNKNOWN_SPLIT",
            split,
            f"Split not found in dataset, available are {available}",
        )
    if not splits:
        for split in sorted(set(num_samples) - dataset_splits - empty_splits):
            report.add(
                "error",
                "MISSING_SPLIT",
                split,
                f"Split declared in infos.yaml with {num_samples[split]} samples "
                "but not found in the stored dataset",
            )
    target_splits = target_splits & dataset_splits

    checksum_report = {}
    # Track shape of each Global feature across all checked splits/samples to
    # detect inconsistent numbers of dimensions (e.g. a Global stored as a vector
    # in one sample and as a matrix in another). Sizes may vary, as for texts.
    global_shape_observations: dict[str, dict[tuple, list[str]]] = {}
    for split in sorted(target_splits):
        dataset = datasetdict[split]
        converter = converterdict[split]

        # Check split-level consistency between metadata, schemas, and storage.
        expected_n = num_samples.get(split)
        actual_n = len(dataset)
        if isinstance(expected_n, int) and expected_n != actual_n:
            report.add(
                "error",
                "SPLIT_COUNT_MISMATCH",
                split,
                f"Expected {expected_n} samples from infos.yaml, found {actual_n}",
            )

        if declared_backend_for_layout != "cgns":
            if split not in constant_schema:
                report.add(
                    "error",
                    "MISSING_CONSTANT_SCHEMA",
                    split,
                    "No constant schema for split",
                )

            if split not in flat_cst:
                report.add(
                    "error",
                    "MISSING_CONSTANT_VALUES",
                    split,
                    "No constant values for split",
                )

        # Deep-check to validate content and detect non valide data in fields (nan inf)
        for idx in _progress(
            range(actual_n),
            desc=f"Checking split {split}",
            show_progress=show_progress,
            total=actual_n,
        ):
            try:
                if declared_backend_for_layout == "zarr" and not _check_zarr_chunks(
                    dataset[idx], f"{split}[{idx}]", report
                ):
                    continue
                sample = converter.to_plaid(dataset, idx)
            except Exception as exc:
                report.add(
                    "error",
                    "SAMPLE_CONVERSION_ERROR",
                    f"{split}[{idx}]",
                    str(exc),
                )
                continue

            # Track whole-sample checksums to detect duplicated data across
            # all checked splits after the per-split loop completes.
            sample_checksum = compute_checksum(sample)
            checksum_report[(idx, split)] = sample_checksum

            times = sample.get_all_time_values()
            if declared_backend_for_layout == "cgns":
                # One file is written per time, whose value is read from the file.
                sample_path = path / "data" / split / f"sample_{idx:09d}"
                n_files = len(list(sample_path.glob("meshes/mesh_*.cgns")))
                if n_files == 0:
                    # An empty sample is written without this directory
                    lost = (sample_path / "meshes").is_dir()
                    report.add(
                        "error" if lost else "warning",
                        "MISSING_MESH",
                        f"{split}[{idx}]",
                        "the mesh files are missing, please copy or download the "
                        "dataset again"
                        if lost
                        else "no mesh file: the sample is empty, or its meshes are lost",
                    )
                if n_files > len(times):
                    report.add(
                        "warning",
                        "DUPLICATED_TIME",
                        f"{split}[{idx}]",
                        f"{n_files} mesh files but {len(times)} distinct times: files "
                        "with the same time hide each other",
                    )

            # Times of each invalid global or coordinate, to report once a value that
            # does not change with time.
            invalid_values: dict[tuple[str, str, int], list[float]] = {}
            seen_globals = set()
            for time in times:
                for global_name in sample.get_global_names(time=time):
                    global_path = "Global/" + global_name
                    value = sample.get_feature_by_path(global_path, time=time)

                    if _is_branch_without_data(sample, global_path, time):
                        continue

                    _record_invalid_value(
                        invalid_values, f"global/{global_name}", value, time
                    )

                    # Record the first observed shape of this Global so we can later
                    # detect dimension mismatches across all checked samples
                    # (across splits). At this point ``_check_numeric_content``
                    # already coerced ``value`` through ``np.asarray`` without
                    # error, so the same call here is safe.
                    if value is not None and global_name not in seen_globals:
                        seen_globals.add(global_name)
                        shape = tuple(np.asarray(value).shape)
                        global_shape_observations.setdefault(
                            global_name, {}
                        ).setdefault(shape, []).append(f"{split}[{idx}]")

                local_bases = sample.get_base_names(time=time)
                for base in local_bases:
                    zone_names = sample.get_zone_names(base=base, time=time)
                    for zone in zone_names:
                        zone_node = sample.get_zone(zone, base=base, time=time)
                        if zone_node is not None and _is_transposed_zone(zone_node[1]):
                            report.add(
                                "warning",
                                "TRANSPOSED_ZONE",
                                f"{split}[{idx}][{time}] {base}/{zone}",
                                "the zone size is transposed, as written by old versions "
                                "of plaid: other arrays with 2 or more dimensions may "
                                "be transposed too, please regenerate the dataset",
                            )
                        for grid in CGU.hasChildType(
                            zone_node or [], "GridCoordinates_t"
                        ):
                            for array in CGU.hasChildType(grid, "DataArray_t"):
                                name = f"{base}/{zone}/{grid[0]}/{array[0]}"
                                _record_invalid_value(
                                    invalid_values, name, array[1], time
                                )
                        for location in CGNS_FIELD_LOCATIONS:
                            field_names = sample.get_field_names(
                                location=location,
                                zone=zone,
                                base=base,
                                time=time,
                            )

                            for f_name in field_names:
                                field_location = f"{split}[{idx}][{time}] {base}/{zone}/{location}/{f_name}"
                                try:
                                    field_value = sample.get_field(
                                        f_name,
                                        location=location,
                                        zone=zone,
                                        base=base,
                                        time=time,
                                    )
                                except ValueError as exc:
                                    # Held by several solution nodes
                                    report.add(
                                        "warning",
                                        "DUPLICATED_FIELD",
                                        field_location,
                                        str(exc),
                                    )
                                    continue
                                issue = _check_numeric_content(field_value)
                                if issue is not None:
                                    report.add(
                                        "warning",
                                        "INVALID_DATA_VALUE A",
                                        field_location,
                                        issue,
                                    )

            for (name, issue, _), issue_times in invalid_values.items():
                if len(issue_times) > 1:
                    issue += f" (same value at times {issue_times})"
                report.add(
                    "warning",
                    "INVALID_DATA_VALUE A",
                    f"{split}[{idx}][{issue_times[0]}] {name}",
                    issue,
                )

    # Report Globals whose dimension/shape is not consistent across all
    # checked samples (across splits).
    for global_name, shape_to_locations in global_shape_observations.items():
        if len({len(shape) for shape in shape_to_locations}) <= 1:
            continue
        details = "; ".join(
            f"shape={shape} at {locations[:5]}"
            + (f" (+{len(locations) - 5} more)" if len(locations) > 5 else "")
            for shape, locations in sorted(
                shape_to_locations.items(), key=lambda kv: str(kv[0])
            )
        )
        report.add(
            "error",
            "GLOBAL_SHAPE_MISMATCH",
            f"global/{global_name}",
            f"Global '{global_name}' has inconsistent numbers of dimensions across samples: {details}",
        )

    # Compare checksums from every checked sample to flag identical sample data.
    samples_by_checksum: dict[str, list[str]] = {}
    for (idx, split), checksum in checksum_report.items():
        samples_by_checksum.setdefault(checksum, []).append(f"{split}[{idx}]")
    for locations in samples_by_checksum.values():
        if len(locations) > 1:
            report.add(
                "warning",
                "DUPLICATED_DATA",
                ", ".join(locations),
                "duplicated sample",
            )
    # If problem definitions are present, verify that their feature references,
    # split names, and sample indices are compatible with the dataset.
    pb_def_dir = path / "problem_definitions"
    if not pb_def_dir.exists():
        for pb_name in sorted(set(problem_definitions or [])):
            report.add(
                "error",
                "PB_DEF_UNKNOWN",
                f"problem_definitions/{pb_name}",
                "Problem definition not found, the dataset has none",
            )
    else:
        try:
            pb_defs = load_problem_definitions_from_disk(path)
        except Exception as exc:
            report.add(
                "error",
                "PB_DEF_READ_ERROR",
                "problem_definitions",
                str(exc),
            )
            return report
        if pb_defs is None:
            report.add(
                "error",
                "PB_DEF_READ_ERROR",
                "problem_definitions",
                "problem_definitions must be a directory",
            )
            return report

        all_features = set(variable_schema.keys())
        for split_cst in flat_cst.values():
            all_features.update(split_cst.keys())
        # The CGNS backend stores self-contained samples and writes no
        # derived feature schema, so we have no authoritative catalogue
        # to validate problem-definition feature paths against. Skip the
        # feature-name checks in that case (split / index checks below
        # still run).
        validate_pb_def_features = declared_backend_for_layout != "cgns"

        target_pb_names = (
            set(problem_definitions) if problem_definitions else set(pb_defs)
        )
        unknown_pb_names = target_pb_names - set(pb_defs)
        for pb_name in sorted(unknown_pb_names):
            available = " and ".join(f'"{x}"' for x in sorted(pb_defs))
            report.add(
                "error",
                "PB_DEF_UNKNOWN",
                f"problem_definitions/{pb_name}",
                f"Problem definition not found, available are {available}",
            )
        target_pb_names = target_pb_names & set(pb_defs)

        for pb_name, pb_def in pb_defs.items():
            if pb_name not in target_pb_names:
                continue
            if validate_pb_def_features:
                for feat in pb_def.input_features:
                    if feat not in all_features:
                        report.add(
                            "error",
                            "PB_DEF_UNKNOWN_INPUT",
                            f"problem_definitions/{pb_name}",
                            f"Unknown input feature: {feat}",
                        )

                for feat in pb_def.output_features:
                    if feat not in all_features:
                        report.add(
                            "error",
                            "PB_DEF_UNKNOWN_OUTPUT",
                            f"problem_definitions/{pb_name}",
                            f"Unknown output feature: {feat}",
                        )

            for split_dict_name in ["train_split", "test_split"]:
                split_dict = getattr(pb_def, split_dict_name)
                if split_dict is None:
                    continue
                for split_name, split_ids in split_dict.items():
                    if split_name not in dataset_splits:
                        report.add(
                            "error",
                            "PB_DEF_UNKNOWN_SPLIT",
                            f"problem_definitions/{pb_name}/{split_dict_name}/{split_name}",
                            f"Unknown split in {split_dict_name}: {split_name}",
                        )
                        continue
                    split_len = len(datasetdict[split_name])
                    ids_list = _resolve_problem_split_indices(split_ids, split_len)
                    if len(ids_list) != len(set(ids_list)):
                        report.add(
                            "error",
                            "PB_DEF_DUPLICATE_INDICES",
                            f"problem_definitions/{pb_name}/{split_dict_name}/{split_name}",
                            f"Duplicated indices in {split_dict_name}",
                        )
                    bad = [i for i in ids_list if i < 0 or i >= split_len]
                    if bad:
                        report.add(
                            "error",
                            "PB_DEF_OUT_OF_RANGE_INDICES",
                            f"problem_definitions/{pb_name}/{split_dict_name}/{split_name}",
                            f"Out-of-range indices in {split_dict_name} (first 10): {bad[:10]}",
                        )
                        continue

                    # Outputs may be intentionally absent from samples declared
                    # in test_split. They are still validated when present.
                    optional_features = (
                        set(pb_def.output_features)
                        if split_dict_name == "test_split"
                        else set()
                    )
                    if ids_list:
                        _check_problem_definition_first_sample_feature_keys(
                            pb_name=pb_name,
                            split_dict_name=split_dict_name,
                            split_name=split_name,
                            idx=ids_list[0],
                            dataset=datasetdict[split_name],
                            converter=converterdict[split_name],
                            input_features=list(pb_def.input_features),
                            output_features=list(pb_def.output_features),
                            report=report,
                            optional_features=optional_features,
                        )

                    features = list(pb_def.input_features) + list(
                        pb_def.output_features
                    )

                    for idx in _progress(
                        ids_list,
                        desc=f"Checking problem {pb_name} {split_dict_name}/{split_name}",
                        show_progress=show_progress,
                        total=len(ids_list),
                    ):
                        _check_problem_definition_sample_features(
                            pb_name=pb_name,
                            split_dict_name=split_dict_name,
                            split_name=split_name,
                            idx=idx,
                            dataset=datasetdict[split_name],
                            converter=converterdict[split_name],
                            features=features,
                            report=report,
                            optional_features=optional_features,
                        )

    return report


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for the dataset checker.

    Returns:
        Configured argument parser for the `plaid-check` command.
    """
    parser = argparse.ArgumentParser(description="Check integrity of a PLAID dataset.")
    parser.add_argument("path", type=Path, help="Path to local PLAID dataset")
    parser.add_argument(
        "--split",
        action="append",
        default=None,
        help="Split to check (can be provided multiple times)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print report in JSON format",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failure",
    )
    parser.add_argument(
        "--problem-definition",
        action="append",
        default=None,
        help="Problem definition to check (can be provided multiple times)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `plaid-check`.

    Args:
        argv: Optional command-line args.

    Returns:
        Process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    report = check_dataset(
        path=args.path,
        splits=args.split,
        show_progress=not args.json,
        problem_definitions=args.problem_definition,
    )

    if args.json:
        print(report.to_json())
    else:
        if not report.messages:
            print(f"[OK] {args.path}: No issue detected")
        else:
            for msg in report.messages:
                print(
                    f"[{msg.severity.upper()}] {msg.code} {msg.location}: {msg.message}"
                )
        counts = report.counts()
        print(
            f"Summary: {counts['error']} error(s), "
            f"{counts['warning']} warning(s), {counts['info']} info message(s)"
        )

    if report.has_errors():
        return 1
    if args.strict and report.has_warnings():
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
