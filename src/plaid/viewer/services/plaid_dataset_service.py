"""Dataset discovery and sample introspection for the PLAID viewer.

This service owns all PLAID-facing logic used by the viewer:

- Discover datasets under a configured root directory.
- Load a split-wise ``(dataset_dict, converter_dict)`` pair through
  :func:`plaid.storage.init_from_disk` and cache it for subsequent calls.
- Materialize PLAID :class:`plaid.Sample` instances via
  ``converter.to_plaid(dataset, index)``, regardless of the underlying
  backend (``hf_datasets``, ``cgns``, ``zarr`` ...).
- Summarize sample contents (bases, zones, fields, times, scalars).
- Report basic validation status via :meth:`Sample.check_completeness`.
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from tqdm import tqdm

from plaid.viewer.config import ViewerConfig
from plaid.viewer.models import (
    DatasetDetail,
    DatasetInfo,
    SampleRef,
    SampleRefDTO,
    SampleSummary,
    ValidationResult,
)

logger = logging.getLogger(__name__)


# Sentinel ``sample_id`` used for streaming datasets, where the only
# addressable sample is "the one currently produced by the iterator".
STREAM_CURSOR_ID = "cursor"


@dataclass
class _StreamCursor:
    """Forward-only cursor over a streaming (``IterableDataset``) split.

    Streaming datasets returned by
    :func:`plaid.storage.init_streaming_from_hub` do not support
    indexing or ``len``. This cursor consumes the underlying iterable
    one sample at a time and caches the most recently produced raw
    record so repeated ``load_sample`` calls (e.g. when the UI loads
    summary then full sample) do not advance the stream.
    """

    iterator: Iterator[Any] | None = None
    position: int = -1  # -1 means "no sample fetched yet".
    current_record: Any | None = None
    exhausted: bool = False
    extras: dict = field(default_factory=dict)


def _safe_list_dir(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(p for p in path.iterdir())


def _array_preview(value, *, max_items: int = 6) -> str | None:
    """Preview a numpy-like array, joining character arrays into strings.

    Args:
        value: Array-like value to preview, or ``None``.
        max_items: Maximum number of elements shown for non-character arrays.

    Returns:
        The formatted preview, or ``None`` if the value cannot be converted.
    """
    if value is None:
        return None
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:  # pragma: no cover - numpy is a transitive dep
        return None
    try:
        arr = np.asarray(value)
    except Exception:  # noqa: BLE001
        return None
    if arr.size == 0:
        return "[]"
    flat = arr.ravel()
    if arr.dtype == np.dtype("S1"):
        return b"".join(flat).decode("utf-8", errors="replace")
    if arr.dtype == np.dtype("U1"):
        return "".join(flat)
    if flat.size <= max_items:
        return np.array2string(arr, separator=", ", threshold=max_items + 1)
    head = np.array2string(flat[:max_items], separator=", ")
    return f"{head[:-1]}, ...] (total {flat.size} values)"


def _collect_data_arrays(cgns_node) -> list[dict[str, object]]:
    """Recursively collect ``DataArray_t`` descriptors under ``cgns_node``.

    Each entry contains the array name, its shape as a list, dtype as a
    string, and a short string preview of the values.
    """
    try:
        from CGNS.PAT import cgnskeywords as CK  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return []

    entries: list[dict[str, object]] = []

    def _walk(node) -> None:
        name, value, children, label = node
        if label == CK.DataArray_ts:
            shape = list(getattr(value, "shape", ())) if value is not None else []
            dtype = str(getattr(value, "dtype", ""))
            entries.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": dtype,
                    "preview": _array_preview(value),
                }
            )
            return
        for child in children or []:
            _walk(child)

    for child in cgns_node[2] or []:
        _walk(child)
    return entries


def _time_spec(times: Any) -> Any:
    """Return stored ``[time, start, end]`` triplets as an ``(n, 3)`` array."""
    import numpy as np  # noqa: PLC0415

    return np.asarray(times, dtype=np.float64).reshape((-1, 3))


def _global_at_time(value: Any, spec: Any, time: float) -> Any:
    """Slice one flat Global at ``time`` as ``Sample.get_global`` would.

    Args:
        value: Concatenated values of all time steps of one Global.
        spec: ``(n, 3)`` triplets of time, start and end (``-1`` for the end, and
            for both if the Global has no value at that time).
        time: Selected sample time.

    Returns:
        The Global at ``time`` (a scalar when it has one element, CGNS
        character arrays for text), or ``None`` if absent at that time.
    """
    import numpy as np  # noqa: PLC0415

    if not isinstance(value, np.ndarray):
        value = np.asarray(value)
    if len(spec) == 1:  # Fast path: one stored time step.
        if spec[0, 0] != time:
            return None
        row = spec[0]
    else:
        rows = np.flatnonzero(spec[:, 0] == time)
        if rows.size == 0:
            return None
        # The last block wins, as when the flat dict is rebuilt into a Sample.
        row = spec[rows[-1]]
    start, end = int(row[1]), int(row[2])
    if start == -1:  # The node exists at this time, but without value.
        return None
    stop = None if end == -1 else end
    selected = value[..., start:stop]
    if selected.ndim == 1 and selected.size and isinstance(selected[0], str):
        selected = np.frombuffer(selected[0].encode("utf-8"), "|S1")
    return selected[0] if getattr(selected, "size", None) == 1 else selected


class PlaidDatasetService:
    """High-level access to PLAID datasets stored under a root directory.

    A dataset is a subdirectory of ``config.datasets_root`` that contains a
    ``data/`` directory readable by :func:`plaid.storage.init_from_disk`.
    The function returns a ``dataset_dict`` and a ``converter_dict`` keyed
    by split name; the viewer iterates splits and addresses samples by
    integer index in ``range(len(dataset_dict[split]))``.
    """

    def __init__(self, config: ViewerConfig) -> None:
        self._config = config
        # Datasets root is kept on the service (not on the frozen config)
        # so it can be changed at runtime through ``set_datasets_root``.
        # ``None`` means no root has been selected yet: discovery methods
        # return empty lists and the UI is expected to prompt the user.
        self._datasets_root: Path | None = (
            Path(config.datasets_root) if config.datasets_root is not None else None
        )
        # Sandbox for interactive root selection. Defaults to the user's
        # home directory when no explicit ``browse_roots`` is configured.
        # The configured ``datasets_root`` is always implicitly allowed so
        # ``list_subdirs`` can start from there.
        browse_roots: list[Path] = [Path(p).expanduser() for p in config.browse_roots]
        if not browse_roots:
            browse_roots = [Path.home()]
        if self._datasets_root is not None:
            # Make sure the startup root is always reachable even if
            # ``browse_roots`` is more restrictive.
            browse_roots.append(self._datasets_root)
        self._browse_roots: tuple[Path, ...] = tuple(
            dict.fromkeys(p.resolve() for p in browse_roots)
        )
        # Cache of (dataset_dict, converter_dict) keyed by dataset_id to
        # avoid re-parsing large arrow/zarr datasets on every call.
        self._store_cache: dict[str, tuple[dict, dict]] = {}
        # Registered Hugging Face Hub repositories that should be exposed
        # as datasets through :func:`plaid.storage.init_streaming_from_hub`.
        # The ``dataset_id`` used throughout the viewer is the raw
        # ``repo_id`` string (e.g. ``"PLAID-lib/VKI-LS59"``), which never
        # collides with a local directory name (it always contains a
        # forward slash).
        self._hub_repos: list[str] = []
        # Per-(dataset_id, split) streaming cursors. Streaming datasets
        # are ``datasets.IterableDataset`` instances without ``__len__``
        # so we cannot index them. We maintain a forward-only cursor
        # instead: ``_cursors[(dataset_id, split)] = (iterator, position,
        # cached_sample)``. ``Next`` consumes the iterator and advances
        # ``position``; ``Reset`` discards the iterator so a fresh one is
        # built on the next access.
        self._cursors: dict[tuple[str, str], _StreamCursor] = {}
        # User-selected feature filter per dataset. ``None`` means "no
        # filter" (load every feature, current default behaviour). An
        # empty list means "all features unselected".
        self._features: dict[str, list[str] | None] = {}
        # Memoised ``(constant_feature_keys, variable_feature_keys)`` per
        # dataset, retrieved through ``load_metadata_from_disk`` or
        # ``load_metadata_from_hub``. Used to (a) populate the UI
        # checkbox list through :meth:`list_available_features` and (b)
        # expand user-selected feature paths with
        # :func:`plaid.utils.cgns_helper.update_features_for_CGNS_compatibility`
        # before handing them to ``init_streaming_from_hub`` (which, unlike
        # :meth:`Converter.to_plaid`, does not expand features by itself).
        self._feature_metadata: dict[str, tuple[list[str], list[str]]] = {}
        # Memoised per-split feature catalogue for a dataset. Unlike
        # ``_feature_metadata`` (which aggregates constants across
        # splits so the UI can offer a union of fields), this mapping
        # preserves the split boundary so :meth:`load_sample` can
        # filter the user's selection down to what a specific split
        # actually carries. ``PlaidSampleConverter.to_plaid`` otherwise
        # raises ``KeyError('Missing features in dataset/converter:
        # ...')`` whenever the request names a path that the split in
        # hand does not know about.
        self._split_feature_metadata: dict[str, dict[str, set[str]]] = {}
        # In-memory LRU of decoded :class:`plaid.Sample` objects keyed by
        # ``(dataset_id, split_key, sample_id, features_tuple)``. The
        # viewer calls :meth:`load_sample` several times per user
        # interaction (one for the VTK artifact, one for globals, one
        # for non-visual bases, one per playback frame, ...). Without
        # this cache each call performs a full ``Converter.to_plaid``
        # decode of the same sample - cheap on the memory-mapped
        # ``hf_datasets`` backend but very expensive on ``zarr``, where
        # every decode reopens hundreds of small chunk files. The cache
        # collapses repeated calls into a single decode for the
        # currently active sample (and the previous one for back-and-
        # forth navigation). Streaming datasets are intentionally
        # bypassed: their ``sample_id`` is the constant
        # :data:`STREAM_CURSOR_ID` sentinel so caching would conflate
        # different cursor positions.
        self._sample_cache: OrderedDict[
            tuple[str, str, str, tuple[str, ...] | None], Any
        ] = OrderedDict()
        self._sample_cache_capacity: int = 2
        # Only dataset served once ``pin_dataset`` has been called.
        self._pinned_dataset_id: str | None = None

    # ----------------------------------------------------------- Discovery

    @property
    def datasets_root(self) -> Path | None:
        """Return the currently active datasets root, or ``None``."""
        return self._datasets_root

    @property
    def browse_roots(self) -> tuple[Path, ...]:
        """Return the sandbox directories for interactive path selection."""
        return self._browse_roots

    @property
    def pinned_dataset_id(self) -> str | None:
        """Return the only dataset that may be read, or ``None`` if not pinned."""
        return self._pinned_dataset_id

    def pin_dataset(self, dataset_id: str) -> None:
        """Refuse to read any dataset other than ``dataset_id``.

        Args:
            dataset_id: The dataset to keep available. An empty string refuses
                every dataset.
        """
        self._pinned_dataset_id = dataset_id

    def check_dataset_access(self, dataset_id: str) -> None:
        """Raise if another dataset is pinned.

        Args:
            dataset_id: Identifier of the requested dataset.

        Raises:
            PermissionError: If ``dataset_id`` is not the pinned dataset.
        """
        if self._pinned_dataset_id not in (None, dataset_id):
            raise PermissionError("The dataset selection is locked.")

    def _clear_dataset_caches(self) -> None:
        """Forget everything read from the previous datasets root.

        The store cache is replaced, not emptied: a background extraction that
        is still opening a dataset then writes to the discarded one.
        """
        self._store_cache = {}
        self._cursors.clear()
        self._features.clear()
        self._feature_metadata.clear()
        self._split_feature_metadata.clear()
        self._sample_cache.clear()

    def set_datasets_root(self, path: Path | str | None) -> Path | None:
        """Change the active datasets root at runtime.

        The new path (when not ``None``) must exist, be a directory, and be
        located under one of ``browse_roots``. All per-dataset caches are
        invalidated so the next discovery call reflects the new root.

        Args:
            path: The new datasets root. ``None`` clears the current root.

        Returns:
            The resolved new datasets root, or ``None`` if cleared.

        Raises:
            ValueError: If the path does not exist, is not a directory, or
                escapes ``browse_roots``.
        """
        # Deferred import so the service module stays importable without
        # write access to the user config directory (e.g. in read-only
        # CI sandboxes that don't touch ``set_datasets_root`` anyway).
        from plaid.viewer.preferences import (  # noqa: PLC0415
            set_last_datasets_root,
        )

        if path is None:
            self._datasets_root = None
            self._clear_dataset_caches()
            set_last_datasets_root(None)
            return None
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError(f"Not a directory: {resolved}")
        self._ensure_within_browse_roots(resolved)
        self._datasets_root = resolved
        self._clear_dataset_caches()
        # Persist the new root so the next launch of the viewer picks it
        # up automatically when ``--datasets-root`` is not provided.
        set_last_datasets_root(resolved)
        return resolved

    def list_subdirs(self, path: Path | str | None = None) -> dict[str, object]:
        """Return immediate subdirectories of ``path`` for the file browser.

        Each entry is tagged with ``is_plaid_candidate`` (``True`` when it
        looks like a PLAID dataset, i.e. contains a ``data/`` subdirectory)
        so the UI can highlight it. The returned ``path`` is always an
        absolute resolved path inside ``browse_roots``.

        Args:
            path: Directory to list. When ``None`` the first browse root is
                used (typically ``$HOME``).

        Returns:
            A dict ``{"path": str, "parent": str | None,
            "entries": [{"name": str, "path": str,
            "is_plaid_candidate": bool}, ...]}``.

        Raises:
            ValueError: If ``path`` is not a directory or escapes the
                sandbox.
        """
        if path is None:
            target = self._browse_roots[0]
        else:
            target = Path(path).expanduser().resolve()
        if not target.is_dir():
            raise ValueError(f"Not a directory: {target}")
        self._ensure_within_browse_roots(target)
        entries: list[dict[str, Any]] = []
        for entry in sorted(target.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name.startswith("."):
                continue
            entries.append(
                {
                    "name": entry.name,
                    "path": str(entry),
                    "is_plaid_candidate": (entry / "data").is_dir(),
                }
            )
        # Rank PLAID candidates first, then alphabetical (stable).
        entries.sort(key=lambda e: (not e["is_plaid_candidate"], e["name"].lower()))
        parent: str | None = None
        if any(
            target != root and root in target.parents for root in self._browse_roots
        ) or (
            target.parent != target
            and any(  # pragma: no cover - alternate browse-root ancestry guard
                target.parent == root or root in target.parent.parents
                for root in self._browse_roots
            )
        ):
            parent = str(target.parent)
        return {
            "path": str(target),
            "parent": parent,
            "entries": entries,
        }

    def _ensure_within_browse_roots(self, path: Path) -> None:
        for root in self._browse_roots:
            try:
                path.relative_to(root)
            except ValueError:
                continue
            return
        roots = ", ".join(str(r) for r in self._browse_roots)
        raise ValueError(f"Path {path} is outside the allowed browse roots ({roots}).")

    def list_datasets(self) -> list[DatasetInfo]:
        """Return a summary of every dataset available to the viewer.

        Local datasets (subdirectories of ``datasets_root``) and registered
        Hugging Face Hub repositories (added via :meth:`add_hub_dataset`)
        are both included, in that order.
        """
        infos: list[DatasetInfo] = []
        root = self._datasets_root
        if root is not None:
            for entry in _safe_list_dir(root):
                if not entry.is_dir():
                    continue
                if not (entry / "data").is_dir():
                    continue
                infos.append(
                    DatasetInfo(
                        dataset_id=entry.name,
                        is_streaming=False,
                        path=str(entry),
                        has_infos=(entry / "infos.yaml").exists()
                        or (entry / "infos.json").exists(),
                        has_problem_definitions=(
                            entry / "problem_definitions"
                        ).is_dir(),
                    )
                )
        for repo_id in self._hub_repos:
            infos.append(
                DatasetInfo(
                    dataset_id=repo_id,
                    is_streaming=True,
                    path=f"hf://{repo_id}",
                    has_infos=False,
                    has_problem_definitions=False,
                )
            )

        return infos

    @property
    def hub_repos(self) -> tuple[str, ...]:
        """Return the list of registered Hugging Face Hub repositories."""
        return tuple(self._hub_repos)

    def add_hub_dataset(self, repo_id: str) -> str:
        """Register a Hugging Face Hub dataset to stream from.

        The dataset is exposed through :func:`plaid.storage.init_streaming_from_hub`
        and appears in :meth:`list_datasets` with ``dataset_id == repo_id``.

        Args:
            repo_id: Hugging Face repository identifier, e.g.
                ``"PLAID-lib/VKI-LS59"``. Must contain a ``/`` separator.

        Returns:
            The normalised ``repo_id``.

        Raises:
            ValueError: If ``repo_id`` is empty or is not a valid
                ``namespace/name`` pair.
        """
        from huggingface_hub.utils import validate_repo_id  # noqa: PLC0415

        normalised = (repo_id or "").strip()
        if not normalised:
            raise ValueError("repo_id must be a non-empty string.")
        if "/" not in normalised:
            raise ValueError(
                f"repo_id {normalised!r} must be of the form 'namespace/name'."
            )
        validate_repo_id(normalised)
        if normalised in self._hub_repos:
            return normalised
        self._hub_repos.append(normalised)
        return normalised

    def remove_hub_dataset(self, repo_id: str) -> None:
        """Unregister a previously added Hugging Face Hub dataset."""
        if repo_id in self._hub_repos:
            self._hub_repos.remove(repo_id)
            self._store_cache.pop(repo_id, None)
            self._features.pop(repo_id, None)
            self._feature_metadata.pop(repo_id, None)
            self._split_feature_metadata.pop(repo_id, None)
            # Drop any streaming cursors owned by the removed dataset.
            self._cursors = {
                key: cur for key, cur in self._cursors.items() if key[0] != repo_id
            }
            self._invalidate_sample_cache(repo_id)

    # ------------------------------------------------------- Feature filter

    def _load_feature_metadata(self, dataset_id: str) -> tuple[list[str], list[str]]:
        """Return ``(constant_feature_keys, variable_feature_keys)`` for a dataset.

        Uses :func:`plaid.storage.common.reader.load_metadata_from_disk` for
        local datasets and :func:`plaid.storage.common.reader.load_metadata_from_hub`
        for registered Hugging Face Hub repositories. The result is
        memoised on the service instance.

        Constant features are aggregated across splits (constant schemas
        in PLAID are split-specific), variable features are global.
        """
        self.check_dataset_access(dataset_id)
        if dataset_id in self._feature_metadata:
            return self._feature_metadata[dataset_id]
        # Deferred imports so the module stays importable without PLAID.
        from plaid.storage.common.reader import (  # noqa: PLC0415
            load_infos_from_disk,
            load_infos_from_hub,
            load_metadata_from_disk,
            load_metadata_from_hub,
        )

        # The CGNS backend stores self-contained samples and intentionally
        # writes no derived constant/variable schema metadata. Detect it
        # from ``infos.yaml`` and return empty feature catalogues so the
        # viewer falls back to inspecting samples directly.
        infos = None
        try:
            if self._is_hub_dataset(dataset_id):
                infos = load_infos_from_hub(dataset_id)
            else:
                infos = load_infos_from_disk(str(self._dataset_dir(dataset_id)))
        except Exception:  # pragma: no cover - defensive
            pass
        if infos is not None and infos.storage_backend == "cgns":
            # CGNS samples are self-contained and the backend deliberately
            # does not write the derived feature metadata used by the other
            # backends. Discover the catalogue from the first sample of each
            # split instead, so base toggles are still available in the UI.
            metadata, per_split = self._load_cgns_feature_metadata(dataset_id)
            self._feature_metadata[dataset_id] = metadata
            self._split_feature_metadata[dataset_id] = per_split
            return metadata

        if self._is_hub_dataset(dataset_id):
            _flat_cst, variable_schema, constant_schema, _cgns_types = (
                load_metadata_from_hub(dataset_id)
            )
        else:
            base = self._dataset_dir(dataset_id)
            _flat_cst, variable_schema, constant_schema, _cgns_types = (
                load_metadata_from_disk(str(base))
            )

        constant_keys: set[str] = set()
        for split_const in (constant_schema or {}).values():
            constant_keys.update(split_const.keys())
        variable_keys = list((variable_schema or {}).keys())
        metadata = (sorted(constant_keys), sorted(variable_keys))
        self._feature_metadata[dataset_id] = metadata
        # Build the per-split catalogue in one pass: variable features
        # are global so every split shares them, but constant features
        # are keyed by split.
        per_split: dict[str, set[str]] = {
            split: set(variable_keys) | set(split_const.keys())
            for split, split_const in (constant_schema or {}).items()
        }
        self._split_feature_metadata[dataset_id] = per_split
        return metadata

    def _load_cgns_feature_metadata(
        self, dataset_id: str
    ) -> tuple[tuple[list[str], list[str]], dict[str, set[str]]]:
        """Discover CGNS paths from the first sample of every split.

        CGNS datasets keep their bases in the sample tree rather than in the
        dataset metadata. The resulting paths intentionally use the same
        catalogue shape as metadata-backed datasets; this keeps the existing
        base/path helpers unchanged for callers.
        """
        from plaid.utils.cgns_helper import flatten_cgns_tree  # noqa: PLC0415

        datasetdict, converterdict = self._open(dataset_id)
        per_split: dict[str, set[str]] = {}
        all_paths: set[str] = set()
        for split, dataset in datasetdict.items():
            try:
                if len(dataset) == 0:
                    per_split[split] = set()
                    continue
                sample = converterdict[split].to_plaid(dataset, 0)
                bases = set(sample.get_base_names())
                paths: set[str] = set()
                flat_tree, _ = flatten_cgns_tree(sample.get_tree())
                for path in flat_tree:
                    head = path.split("/", 1)[0]
                    if (
                        head in bases
                        and head != "Global"
                        and not head.endswith("_times")
                    ):
                        paths.add(path)
                per_split[split] = paths
                all_paths.update(paths)
            except Exception:  # noqa: BLE001 - discovery must not break dataset listing
                logger.exception(
                    "Failed to discover CGNS paths for %s/%s", dataset_id, split
                )
                per_split[split] = set()
        return (sorted(all_paths), []), per_split

    def _split_feature_keys(self, dataset_id: str, split_key: str) -> set[str]:
        """Return the feature catalogue of a single split.

        Ensures the per-split mapping is populated (it is filled as a
        side effect of :meth:`_load_feature_metadata`). Falls back to
        the dataset-wide union when the split name is not recorded
        (typical for streaming datasets that expose a single
        ``__default__`` split).
        """
        if dataset_id not in self._split_feature_metadata:
            self._load_feature_metadata(dataset_id)
        per_split = self._split_feature_metadata.get(dataset_id, {})
        if split_key in per_split:
            return per_split[split_key]
        constant_keys, variable_keys = self._load_feature_metadata(dataset_id)
        return set(constant_keys) | set(variable_keys)

    def list_available_features(self, dataset_id: str) -> list[str]:
        """Return the feature paths offered to the user for filtering.

        The viewer only exposes paths that are CGNS *fields* (i.e. what
        :func:`plaid.containers.utils.get_feature_details_from_path`
        classifies as ``type == "field"``). Globals, coordinates,
        element connectivities, boundary conditions, etc. are hidden
        because they are not what the user means when they want to
        "filter the displayed features" in a 3D viewer.

        Paths ending in ``_times`` (time-series bookkeeping duplicates
        of a field, e.g. ``Base_.../FlowSolution/Pressure_times``) are
        also filtered out: they are artefacts of the temporal storage
        layout, not distinct physical quantities the user would want to
        toggle.
        """
        # Deferred import - the helper lives in PLAID's containers module.
        from plaid.containers.utils import (  # noqa: PLC0415
            get_feature_details_from_path,
        )

        constant_keys, variable_keys = self._load_feature_metadata(dataset_id)
        candidates = set(constant_keys) | set(variable_keys)
        fields: list[str] = []
        for path in candidates:
            if path.endswith("_times"):
                continue
            try:
                details = get_feature_details_from_path(path)
            except Exception:  # noqa: BLE001 - malformed path, skip
                continue
            # Only expose "genuine" field paths - i.e. those that carry
            # a ``name`` entry in ``details``. Some variants returned by
            # :func:`get_feature_details_from_path` are typed as
            # ``"field"`` but describe a container (e.g. a
            # ``FlowSolution_t`` node) rather than a specific data array,
            # and therefore have no ``name``. Filtering on ``name``
            # removes those from the UI while keeping every real scalar
            # / vector field the user can actually plot.
            # ``GridLocation`` nodes are CGNS metadata (they describe
            # *where* a field lives, e.g. ``Vertex`` vs ``CellCenter``)
            # rather than a plottable field, so they must not appear in
            # the viewer's feature selection.
            name = details.get("name")
            if details.get("type") == "field" and name and name != "GridLocation":
                fields.append(path)
        return sorted(fields)

    def get_features(self, dataset_id: str) -> list[str] | None:
        """Return the active feature filter for ``dataset_id``.

        ``None`` means "no filter": every feature is loaded (default
        behaviour). An explicit empty list means "no feature selected".
        """
        return self._features.get(dataset_id)

    def list_available_bases(self, dataset_id: str) -> list[str]:
        """Return the unique CGNS base prefixes (e.g. ``Base_2_2``).

        Derived from the constant/variable feature catalogues, so the
        list is available *before* any sample has been loaded - which
        lets the trame UI populate the "Base" toggle as soon as a
        dataset is selected. The synthetic ``Globals`` base is
        excluded; it is exposed separately by
        :meth:`list_globals_paths` and surfaced as its own toggle in
        the side drawer.
        """
        constant_keys, variable_keys = self._load_feature_metadata(dataset_id)
        bases: set[str] = set()
        for path in set(constant_keys) | set(variable_keys):
            if not path:
                continue
            head = path.split("/", 1)[0]
            # Skip the synthetic PLAID ``Global`` / ``Global_times`` base
            # (sample-level scalars / tensors); they are surfaced through
            # the dedicated "Globals" toggle in the side drawer.
            if head in {"Global", "Global_times"}:
                continue
            # Skip ``Base_X_Y_times`` bookkeeping bases - they are
            # PLAID time-series duplicates of their companion
            # ``Base_X_Y`` and are not separately renderable.
            if head.startswith("Base_") and not head.endswith("_times"):
                bases.add(head)
        return sorted(bases)

    def list_base_paths(self, dataset_id: str, base: str) -> list[str]:
        """Return every PLAID feature path declared under ``base``.

        Used by the trame "Base" toggle to translate a base pick into
        a concrete feature list passed to :meth:`set_features`. The
        returned paths span both constant and variable schemas, so
        :meth:`Converter.to_plaid` can rebuild the *mesh* of that base
        (and any field declared at the dataset level) without pulling
        in unrelated bases.

        ``Base_X_Y`` and ``Base_X_Y_times`` paths are both returned
        when present so the time-series bookkeeping companion of the
        chosen base is loaded along with it.
        """
        constant_keys, variable_keys = self._load_feature_metadata(dataset_id)
        prefix = f"{base}/"
        prefix_times = f"{base}_times/"
        return sorted(
            p
            for p in set(constant_keys) | set(variable_keys)
            if p.startswith(prefix) or p.startswith(prefix_times)
        )

    def list_globals_paths(self, dataset_id: str) -> list[str]:
        """Return every PLAID feature path that lives under ``Global/``.

        Used by the trame UI to translate the "Globals" toggle into a
        concrete feature list passed to :meth:`set_features`. PLAID
        identifies sample-level scalars / tensors with a singular
        ``Global`` base (and a companion ``Global_times`` base for time
        series), so we accept exactly those two prefixes.
        """
        constant_keys, variable_keys = self._load_feature_metadata(dataset_id)
        return sorted(
            p
            for p in set(constant_keys) | set(variable_keys)
            if p.startswith("Global/") or p.startswith("Global_times/")
        )

    def set_features(
        self, dataset_id: str, features: list[str] | None
    ) -> list[str] | None:
        """Set (or clear) the active feature filter for ``dataset_id``.

        Only the *user-visible* field paths (those returned by
        :meth:`list_available_features`) are stored. Geometric supports
        (coordinates, element connectivities, boundary conditions,
        ``GridLocation`` metadata, ``_times`` bookkeeping paths, ...)
        required to render the selected fields are handled transparently
        by :meth:`Converter.to_plaid`, which runs
        :func:`~plaid.utils.cgns_helper.update_features_for_CGNS_compatibility`
        internally against its *own* per-split
        ``constant_features`` / ``variable_features`` catalogues. We
        therefore never pre-expand the selection here - doing so would
        use the dataset-wide (union) catalogue and, on splits whose
        data does not contain the selected fields, would hand PLAID a
        list of coordinates *without the fields that justify them* and
        trigger ``Missing features in dataset/converter`` in the CGNS
        expander.

        For disk-backed datasets the filter is applied on every call to
        :meth:`Converter.to_plaid` during :meth:`load_sample`. For
        streaming (Hugging Face Hub) datasets it is injected into
        :func:`plaid.storage.init_streaming_from_hub` *before* any
        sample is consumed; we therefore invalidate the cached
        ``(datasetdict, converterdict)`` and any open streaming cursors
        so the next :meth:`_open` call rebuilds them with the new
        feature list.

        Args:
            dataset_id: Target dataset identifier.
            features: Field paths to keep (subset of
                :meth:`list_available_features`), or ``None`` to clear
                the filter and load every feature.

        Returns:
            The normalised, deduplicated feature list (``None`` when no
            filter is active).

        Raises:
            ValueError: If ``features`` contains paths not declared in
                the dataset metadata.
        """
        if features is None:
            normalised: list[str] | None = None
        else:
            normalised = sorted(dict.fromkeys(str(f) for f in features))
            all_keys = set(self._load_feature_metadata(dataset_id)[0]) | set(
                self._load_feature_metadata(dataset_id)[1]
            )
            unknown = [f for f in normalised if f not in all_keys]
            if unknown:
                raise ValueError(
                    f"Unknown features for dataset {dataset_id!r}: {unknown}"
                )
        self._features[dataset_id] = normalised
        # Invalidate store cache so streaming datasets rebuild their
        # IterableDataset with the new feature list. For disk datasets
        # this is not strictly required (features are applied on each
        # ``to_plaid`` call) but keeping a single invalidation policy is
        # simpler and does not hurt performance measurably.
        self._store_cache.pop(dataset_id, None)
        self._cursors = {
            key: cur for key, cur in self._cursors.items() if key[0] != dataset_id
        }
        self._invalidate_sample_cache(dataset_id)
        return normalised

    def _invalidate_sample_cache(self, dataset_id: str) -> None:
        """Drop cached decoded samples that belong to ``dataset_id``."""
        self._sample_cache = OrderedDict(
            (key, value)
            for key, value in self._sample_cache.items()
            if key[0] != dataset_id
        )

    def is_streaming(self, dataset_id: str) -> bool:
        """Return ``True`` when ``dataset_id`` is a Hugging Face Hub stream.

        Streaming datasets have no ``__len__`` on their splits and must be
        navigated forward-only through :meth:`advance_stream_cursor` /
        :meth:`reset_stream_cursor` rather than indexed.
        """
        if not self._is_hub_dataset(dataset_id):
            return False
        try:
            datasetdict, _ = self._open(dataset_id)
        except Exception:  # noqa: BLE001
            return True
        return not all(hasattr(ds, "__len__") for ds in datasetdict.values())

    def get_dataset(self, dataset_id: str) -> DatasetDetail:
        """Return detailed information about a single dataset."""
        if self._is_hub_dataset(dataset_id):
            splits = self._splits_with_counts(dataset_id)
            return DatasetDetail(
                dataset_id=dataset_id,
                is_streaming=True,
                path=f"hf://{dataset_id}",
                has_infos=False,
                has_problem_definitions=False,
                splits=splits,
                infos=None,
                problem_definitions=[],
            )
        base = self._dataset_dir(dataset_id)
        splits = self._splits_with_counts(dataset_id)
        pb_defs_dir = base / "problem_definitions"
        pb_defs = (
            [
                p.stem
                for p in _safe_list_dir(pb_defs_dir)
                if p.suffix in {".yaml", ".yml"}
            ]
            if pb_defs_dir.is_dir()
            else []
        )
        return DatasetDetail(
            dataset_id=dataset_id,
            is_streaming=False,
            path=str(base),
            has_infos=(base / "infos.yaml").exists() or (base / "infos.json").exists(),
            has_problem_definitions=bool(pb_defs),
            splits=splits,
            infos=self._load_infos(base),
            problem_definitions=pb_defs,
        )

    def list_samples(self, dataset_id: str) -> list[SampleRefDTO]:
        """Return every sample reference available in a dataset.

        For disk-backed datasets, sample ids are the zero-based integer
        indices used with ``converter.to_plaid(dataset, index)``. For
        streaming datasets (Hugging Face Hub), each split contributes a
        single reference whose ``sample_id`` is the
        :data:`STREAM_CURSOR_ID` sentinel; the actual sample is obtained
        by advancing the per-split cursor with
        :meth:`advance_stream_cursor`.
        """
        datasetdict, _ = self._open(dataset_id)
        streaming = self.is_streaming(dataset_id)

        refs: list[SampleRef] = []
        for split, ds in datasetdict.items():
            split_key = None if split == "__default__" else split
            if streaming:
                refs.append(
                    SampleRef(
                        dataset_id=dataset_id,
                        split=split_key,
                        sample_id=STREAM_CURSOR_ID,
                    )
                )
                continue
            for index in range(len(ds)):
                refs.append(
                    SampleRef(
                        dataset_id=dataset_id,
                        split=split_key,
                        sample_id=str(index),
                    )
                )
        return [SampleRefDTO.from_ref(ref) for ref in refs]

    def extract_globals(
        self,
        dataset_id: str,
        *,
        time_step: str | None = None,
        progress: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, list[dict[str, object]]]:
        """Read all Global columns for every sample in every local split.

        Non-CGNS backends read the flat Global arrays directly and slice the
        selected time step themselves: building a PLAID ``Sample`` (CGNS tree)
        per row dominated the extraction time of wide datasets.

        Args:
            dataset_id: Identifier of a disk-backed dataset.
            time_step: ``first`` or ``last`` available step per sample;
                ``None`` retains the original, unsliced Global columns.
            progress: Optional callback receiving the split name, the number
                of samples read so far in that split and its size.

        Returns:
            A mapping of split names to records with ``sample_id`` and
            ``values`` (selected or unmodified Global values). The special
            ``__default__`` key represents an unsplit dataset.

        Raises:
            ValueError: If the dataset is a forward-only stream or the time
                selection is invalid.
        """
        if time_step not in (None, "first", "last"):
            raise ValueError(f"Invalid Global time step: {time_step}")
        if self._is_hub_dataset(dataset_id):
            raise ValueError(
                "Globals exploration is unavailable for streaming datasets."
            )

        datasets, converters = self._open(dataset_id)
        result: dict[str, list[dict[str, object]]] = {}
        for split, dataset in datasets.items():
            converter = converters[split]
            split_features = set(getattr(converter, "variable_features", set())) | set(
                getattr(converter, "constant_features", set())
            )
            global_features = sorted(
                feature for feature in split_features if feature.startswith("Global/")
            )
            is_cgns = getattr(converter, "backend", None) == "cgns"
            variable_globals: list[str] = []
            constants: dict[str, Any] = {}
            value_names: list[str] = []
            constant_specs: dict[str, Any] = {}
            if not is_cgns:
                # The ``Global`` base and its times contribute to the sample
                # time axis exactly as in ``Converter.to_plaid``.
                read_features = [
                    feature
                    for feature in ["Global", "Global_times", *global_features]
                    if feature in split_features
                ]
                variable_globals = [
                    feature
                    for feature in read_features
                    if feature in converter.variable_features
                ]
                constants = {
                    feature: converter.flat_cst[feature]
                    for feature in read_features
                    if feature in converter.constant_features
                }
                value_names = [
                    feature
                    for feature in global_features
                    if not feature.endswith("_times")
                ]
                # Time specifications of constant Globals are shared by all
                # samples, so parse them once per split.
                constant_specs = {
                    name: _time_spec(constants[f"{name}_times"])
                    for name in ["Global", *value_names]
                    if constants.get(f"{name}_times") is not None
                }
            records: list[dict[str, object]] = []
            total = len(dataset)
            for index in tqdm(range(total), desc=f"Globals Extraction split: {split}"):
                if progress is not None:
                    progress(split, index, total)
                if is_cgns:
                    # CGNS currently ignores ``features`` in Converter.to_plaid.
                    # Keep its historical path and do not claim selective I/O.
                    sample = converter.to_plaid(dataset, index)
                    time = None
                    if time_step is not None:
                        all_times = sample.get_all_time_values()
                        time = (
                            min(all_times) if time_step == "first" else max(all_times)
                        )
                    values = {
                        f"Global/{name}": sample.get_global(name, time=time)
                        for name in sample.get_global_names()
                    }
                elif not global_features:
                    # An empty feature list is not equivalent to no read: some
                    # backends interpret it as a request for the complete sample.
                    values = {}
                else:
                    values = converter.backend_spec.to_var_sample_dict(
                        dataset, index, features=variable_globals
                    )
                    values.update(constants)
                    if time_step is not None:
                        values = self._globals_at_time_step(
                            values, value_names, constant_specs, time_step
                        )
                    else:
                        # Preserve the stored arrays and their time companions.
                        # Sample.get_global(time=None) would select only the
                        # default timestamp and truncate transient histories.
                        values = {
                            feature: values[feature]
                            for feature in global_features
                            if feature in values
                        }
                records.append({"sample_id": str(index), "values": values})
            if progress is not None:
                progress(split, total, total)
            result[split] = records
        return result

    @staticmethod
    def _globals_at_time_step(
        flat: dict[str, Any],
        names: list[str],
        constant_specs: dict[str, Any],
        time_step: str,
    ) -> dict[str, object]:
        """Select the first or last sample time from flat Global arrays.

        Args:
            flat: Flat values and ``_times`` companions of one sample.
            names: Global feature paths, without time companions.
            constant_specs: Pre-parsed time specifications of constants.
            time_step: ``first`` or ``last``.

        Returns:
            Values at the selected time for every stored Global, ``None`` for
            Globals that only exist at other times of the sample.
        """
        specs = {}
        for name in ["Global", *names]:
            if flat.get(name) is None:
                continue  # Missing values do not create a time step.
            spec = constant_specs.get(name)
            if spec is None and flat.get(f"{name}_times") is not None:
                spec = _time_spec(flat[f"{name}_times"])
            if spec is not None:
                specs[name] = spec
        times = {float(time) for spec in specs.values() for time in spec[:, 0]}
        if not times:
            return {}
        time = min(times) if time_step == "first" else max(times)
        return {
            name: _global_at_time(flat[name], specs[name], time)
            for name in names
            if name in specs
        }

    # --------------------------------------------------- Streaming cursors

    def stream_cursor_position(self, dataset_id: str, split: str | None) -> int:
        """Return the current forward position of a streaming cursor.

        Returns ``-1`` before the first call to :meth:`advance_stream_cursor`.
        """
        cursor = self._cursors.get(self._cursor_key(dataset_id, split))
        return cursor.position if cursor is not None else -1

    def advance_stream_cursor(self, dataset_id: str, split: str | None) -> SampleRef:
        """Consume the next record from the stream and return its ref.

        The returned :class:`SampleRef` always carries the
        :data:`STREAM_CURSOR_ID` sentinel in its ``sample_id``; the
        underlying record is cached on the service so a subsequent
        :meth:`load_sample` call returns the freshly fetched sample.

        Raises:
            StopIteration: If the underlying stream is exhausted.
        """
        key = self._cursor_key(dataset_id, split)
        cursor = self._cursors.get(key)
        if cursor is None or cursor.iterator is None:
            cursor = self._build_cursor(dataset_id, split)
            self._cursors[key] = cursor
        try:
            assert cursor.iterator is not None  # set by _build_cursor
            record = next(cursor.iterator)
        except StopIteration:
            cursor.exhausted = True
            raise
        cursor.current_record = record
        cursor.position += 1
        return SampleRef(
            dataset_id=dataset_id,
            split=split,
            sample_id=STREAM_CURSOR_ID,
        )

    def reset_stream_cursor(self, dataset_id: str, split: str | None) -> None:
        """Rebuild a fresh iterator for ``(dataset_id, split)``.

        The cached record is discarded and the position reset to ``-1``
        so the next :meth:`advance_stream_cursor` call yields the first
        sample again.
        """
        key = self._cursor_key(dataset_id, split)
        self._cursors[key] = self._build_cursor(dataset_id, split)

    @staticmethod
    def _cursor_key(dataset_id: str, split: str | None) -> tuple[str, str]:
        return dataset_id, split if split is not None else "__default__"

    def _build_cursor(self, dataset_id: str, split: str | None) -> _StreamCursor:
        datasetdict, _ = self._open(dataset_id)
        split_key = split if split is not None else "__default__"
        if split_key not in datasetdict and len(datasetdict) == 1:
            split_key = next(iter(datasetdict))
        if split_key not in datasetdict:
            raise KeyError(
                f"Split {split!r} not found in dataset {dataset_id!r}; "
                f"available splits: {sorted(datasetdict.keys())}"
            )
        return _StreamCursor(iterator=iter(datasetdict[split_key]))

    # -------------------------------------------------------------- Samples

    def load_sample(self, ref: SampleRef):
        """Return a PLAID :class:`plaid.Sample` for the given reference.

        Uses ``converter.to_plaid(dataset, index)`` to rebuild the sample
        from whatever backend store (hf_datasets, cgns, zarr) is in use.

        For random-access (non-streaming) samples, results are memoised
        in a small LRU keyed on
        ``(dataset_id, split_key, sample_id, features_tuple)`` so that
        repeated calls within the same UI interaction (summary, globals,
        non-visual bases, paraview artifact build, playback frames, ...)
        only incur a single ``Converter.to_plaid`` decode. The cache is
        invalidated whenever the active feature filter, datasets root,
        or hub registration changes. Streaming samples bypass the cache
        because their ``sample_id`` is the constant
        :data:`STREAM_CURSOR_ID` sentinel.
        """
        datasetdict, converterdict = self._open(ref.dataset_id)
        split_key = ref.split if ref.split is not None else "__default__"
        if split_key not in datasetdict:
            # Fallback: some converters return a single unnamed split.
            if len(datasetdict) == 1:
                split_key = next(iter(datasetdict))
            else:
                raise KeyError(
                    f"Split {ref.split!r} not found in dataset {ref.dataset_id!r}; "
                    f"available splits: {sorted(datasetdict.keys())}"
                )
        dataset = datasetdict[split_key]
        converter = converterdict[split_key]
        # Streaming datasets expose a forward-only cursor rather than
        # random access. The viewer drives the cursor explicitly via
        # ``advance_stream_cursor`` and then calls ``load_sample`` with
        # ``sample_id == STREAM_CURSOR_ID`` to materialise the PLAID
        # sample from the most recently consumed raw record.
        if ref.sample_id == STREAM_CURSOR_ID:
            cursor = self._cursors.get(self._cursor_key(ref.dataset_id, ref.split))
            if cursor is None or cursor.current_record is None:
                # Auto-advance once so a fresh selection behaves like
                # "show me the first sample".
                self.advance_stream_cursor(ref.dataset_id, ref.split)
                cursor = self._cursors[self._cursor_key(ref.dataset_id, ref.split)]
            # Streaming converters use ``sample_to_plaid`` (single record)
            # rather than ``to_plaid(dataset, index)`` (random access).
            return converter.sample_to_plaid(cursor.current_record)

        try:
            index = int(ref.sample_id)
        except ValueError as exc:
            raise ValueError(
                f"Invalid sample id {ref.sample_id!r}; expected an integer index."
            ) from exc
        features = self._features.get(ref.dataset_id)
        cache_key = (
            ref.dataset_id,
            split_key,
            ref.sample_id,
            tuple(features) if features is not None else None,
        )
        cached = self._sample_cache.get(cache_key)
        if cached is not None:
            self._sample_cache.move_to_end(cache_key)
            return cached
        sample = self._decode_sample(ref, converter, dataset, index, features)
        self._sample_cache[cache_key] = sample
        if len(self._sample_cache) > self._sample_cache_capacity:
            self._sample_cache.popitem(last=False)
        return sample

    def _decode_sample(
        self,
        ref: SampleRef,
        converter: Any,
        dataset: Any,
        index: int,
        features: list[str] | None,
    ):
        """Materialise a PLAID sample via ``converter.to_plaid``.

        Pure (no caching) counterpart of :meth:`load_sample` for
        random-access samples. The caching layer is intentionally kept
        in :meth:`load_sample` so this helper stays a faithful mirror
        of the previous direct-decode logic.
        """
        if features is None:
            # No filter active: load every feature.
            return converter.to_plaid(dataset, index)
        # ``features`` is a (possibly empty) list: the filter IS active.
        # We must not fall through to the unfiltered branch, otherwise
        # an empty selection would load every feature instead of none.
        #
        # Feature schemas are split-specific in PLAID: the UI dropdown
        # aggregates every split's catalogue, so a user-selected field
        # may be absent from the current split. ``Converter.to_plaid``
        # runs :func:`~plaid.utils.cgns_helper.update_features_for_CGNS_compatibility`
        # internally against its own per-split ``constant_features`` /
        # ``variable_features`` and raises
        # ``KeyError('Missing features in dataset/converter: ...')``
        # for any unknown path. We therefore intersect the user's
        # field selection with the split's catalogue first. Geometric
        # supports required to render the kept fields are added by the
        # converter itself on the ``to_plaid`` call.
        split_constant = set(getattr(converter, "constant_features", set()))
        split_variable = set(getattr(converter, "variable_features", set()))
        split_keys = split_constant | split_variable
        selected = [f for f in features if f in split_keys]
        # The split's feature catalogue contains more than the fields
        # the user can toggle in the UI: it also carries CGNS
        # bookkeeping paths (coordinates, element connectivities,
        # ``GridLocation`` metadata, ``_times`` series, ...) and the
        # paths backing the sample's globals / scalars. Those entries
        # must always be loaded, otherwise the rendered sample would
        # lose its mesh and the "Globals" panel would be empty.
        #
        # We therefore compute the set of "user-controllable" field
        # paths (the same set the UI exposes through
        # :meth:`list_available_features`) and re-inject *only* the
        # remaining split paths. Filtering by
        # ``set(user_visible) - set(selected)`` is not enough: we have
        # to build the complement inside the current split so that
        # constant fields the user deselected are genuinely dropped.
        user_visible = set(self.list_available_features(ref.dataset_id))
        # ``_times`` bookkeeping paths are hidden from the UI but
        # semantically follow their companion field: toggling ``sdf`` on
        # or off must also toggle ``sdf_times``. Treat them as linked
        # to their base path so deselecting a field genuinely drops
        # both entries (and re-selecting a field adds both back).
        user_visible_linked = user_visible | {f"{path}_times" for path in user_visible}
        selected_linked = set(selected) | {
            f"{path}_times" for path in selected if f"{path}_times" in split_keys
        }
        # PLAID stores sample-level scalars / tensors under a synthetic
        # ``Global`` (and ``Global_times``) base. Those paths are
        # *user-controllable* through the dedicated "Globals" toggle in
        # the trame side drawer (they are passed verbatim in
        # ``features`` when the toggle is on), so they must NOT be
        # re-injected by ``always_keep``. Otherwise PLAID would load
        # the entire globals catalogue regardless of the user's
        # selection. Exclude every ``Global/...`` and
        # ``Global_times/...`` path (and the bare base names handled by
        # ``update_features_for_CGNS_compatibility``) from the
        # "always keep" set so toggling Globals genuinely turns the
        # descriptor list on and off.
        globals_paths = {
            p
            for p in split_keys
            if p == "Global"
            or p == "Global_times"
            or p.startswith("Global/")
            or p.startswith("Global_times/")
        }
        always_keep = split_keys - user_visible_linked - globals_paths
        augmented = sorted(selected_linked | always_keep)
        if not augmented:
            # Split has no bookkeeping paths AND user-selected fields
            # were all absent from this split: nothing sensible to
            # filter with. Fall back to the unfiltered load so the user
            # still sees *something* (the raw sample).
            return converter.to_plaid(dataset, index)
        try:
            return converter.to_plaid(dataset, index, features=augmented)
        except KeyError:
            # ``augmented`` can itself contain paths that the CGNS
            # expander or the HF bridge reject (bookkeeping entries not
            # materialised as columns in the backend store). A
            # ``KeyError("Missing features in …")`` from that code path
            # should not be user-facing: degrade gracefully to an
            # unfiltered load.
            return converter.to_plaid(dataset, index)

    def get_sample_summary(self, ref: SampleRef) -> SampleSummary:
        """Return a minimal summary of the PLAID sample."""
        sample = self.load_sample(ref)
        times = self._time_keys(sample)
        bases, zones_by_base, fields_by_base = self._describe_tree(sample, times)
        globals_dict = {
            name: str(sample.get_scalar(name)) for name in sample.get_scalar_names()
        }
        return SampleSummary(
            ref=SampleRefDTO.from_ref(ref),
            n_times=len(times),
            time_values=list(times),
            bases=bases,
            zones_by_base=zones_by_base,
            fields_by_base=fields_by_base,
            globals=globals_dict,
        )

    def list_time_values(self, ref: SampleRef) -> list[float]:
        """Return the sorted list of time values available for a sample.

        Thin wrapper around :meth:`plaid.Sample.get_all_time_values`
        that always returns a ``list[float]`` (it may be empty for static
        samples).
        """
        sample = self.load_sample(ref)
        try:
            times = sample.get_all_time_values()
        except Exception:  # noqa: BLE001 - defensive, PLAID shouldn't raise
            return []
        return sorted(float(t) for t in times)

    @staticmethod
    def _describe_globals_for_sample(
        sample, *, time: float | None = None
    ) -> list[dict[str, object]]:
        """Return PLAID globals descriptors for an already-loaded sample.

        Pure helper extracted from :meth:`describe_globals` so the
        viewer can pre-compute globals for every timestep in one
        :meth:`load_sample` call (see :meth:`describe_globals_all_times`).

        ``IterationValues`` and ``TimeValues`` are CGNS bookkeeping
        arrays that describe the time axis, not physical scalars, so
        they are filtered out.
        """
        kwargs = {"time": time} if time is not None else {}
        try:
            names = sample.get_global_names(**kwargs)
        except TypeError:
            names = sample.get_global_names()
        entries: list[dict[str, object]] = []
        for name in names:
            if name in {"IterationValues", "TimeValues"}:
                continue
            try:
                value = sample.get_global(name, **kwargs)
            except TypeError:
                value = sample.get_global(name)
            except Exception:  # noqa: BLE001 - skip unreadable globals
                continue
            shape = list(getattr(value, "shape", ())) if value is not None else []
            dtype = str(getattr(value, "dtype", type(value).__name__))
            entries.append(
                {
                    "name": name,
                    "shape": shape,
                    "dtype": dtype,
                    "preview": _array_preview(value),
                }
            )
        return entries

    def describe_globals(
        self, ref: SampleRef, *, time: float | None = None
    ) -> list[dict[str, object]]:
        """Return PLAID global scalars/tensors reported by the sample.

        Uses :meth:`plaid.Sample.get_global_names` to enumerate globals
        and :meth:`plaid.Sample.get_global` to fetch each value, so only
        the "real" globals exposed by PLAID's API are reported. The CGNS
        bookkeeping arrays ``IterationValues`` and ``TimeValues`` (which
        describe time steps, not physical scalars) are filtered out.

        Args:
            ref: The sample to inspect.
            time: Optional time value; when ``None`` the sample's first
                available time (or the static value) is used.

        Returns:
            A list of ``{"name": str, "shape": list[int], "dtype": str,
            "preview": str | None}`` descriptors, one per global.
        """
        sample = self.load_sample(ref)
        return self._describe_globals_for_sample(sample, time=time)

    def describe_globals_all_times(
        self, ref: SampleRef
    ) -> tuple[list[dict[str, object]], dict[float, list[dict[str, object]]]]:
        """Return globals descriptors for every time step of a sample.

        Performs a single :meth:`load_sample` call (which goes through
        the in-memory LRU) and then iterates over every time value
        exposed by :meth:`plaid.Sample.get_all_time_values`,
        building a ``{time: [globals_entries]}`` snapshot. The trame
        playback loop can then refresh the globals panel by indexing
        into this dict instead of triggering a fresh service call (and
        risking a per-frame decode on backends that bypass the cache).

        Args:
            ref: The sample to inspect.

        Returns:
            A pair ``(static, by_time)`` where ``static`` is the
            time-less globals listing (used as a fallback when the
            sample has no time axis or the requested time is missing)
            and ``by_time`` maps each available ``float`` time value
            to its globals descriptors.
        """
        sample = self.load_sample(ref)
        static = self._describe_globals_for_sample(sample, time=None)
        try:
            times = sample.get_all_time_values()
        except Exception:  # noqa: BLE001 - defensive, PLAID shouldn't raise
            times = []
        by_time: dict[float, list[dict[str, object]]] = {}
        for raw_time in times:
            t = float(raw_time)
            by_time[t] = self._describe_globals_for_sample(sample, time=t)
        return static, by_time

    def describe_non_visual_bases(
        self, ref: SampleRef
    ) -> dict[str, list[dict[str, object]]]:
        """Return data arrays of CGNS bases that carry no zones.

        Some datasets store auxiliary tensors (constants, global reference
        values, look-up tables, ...) inside a CGNS base that has no
        ``Zone_t`` children, so VTK cannot render them as geometry. This
        method returns, for each zone-less base, a list of descriptors
        ``{"name": str, "shape": list[int], "dtype": str,
        "preview": str | None}`` suitable for display in the viewer.

        Args:
            ref: The sample to inspect.

        Returns:
            A mapping from base name to a list of data-array descriptors.
            Bases that do contain zones are omitted.
        """
        sample = self.load_sample(ref)
        times = self._time_keys(sample)
        if not times:
            return {}
        try:
            from CGNS.PAT import cgnskeywords as CK  # noqa: PLC0415
            from CGNS.PAT import cgnsutils as CU  # noqa: PLC0415
        except ImportError:  # pragma: no cover - defensive
            return {}
        tree = sample.data[times[0]]
        summary: dict[str, list[dict[str, object]]] = {}
        for base_node in (
            CU.hasChildType(tree, CK.CGNSBase_ts) or []
        ):  # pragma: no cover - CGNS tree introspection
            if CU.hasChildType(base_node, CK.Zone_ts):
                continue
            summary[str(base_node[0])] = _collect_data_arrays(base_node)
        return summary

    def get_sample_validation(self, ref: SampleRef) -> ValidationResult:
        """Check basic sample completeness using PLAID's built-in validator."""
        warnings: list[str] = []
        errors: list[str] = []
        try:
            sample = self.load_sample(ref)
        except Exception as exc:  # noqa: BLE001 - surface error to API caller
            # Always log the full traceback: ``str(exc)`` can be empty
            # for some C-extension exceptions (VTK / CGNS / HDF5), in
            # which case the API response would otherwise reduce to a
            # bare "Failed to load sample:" with no diagnostic value.
            logger.exception("Failed to load sample %s", ref.encode())
            message = str(exc) or exc.__class__.__name__
            return ValidationResult(
                ref=SampleRefDTO.from_ref(ref),
                ok=False,
                errors=[f"Failed to load sample ({type(exc).__name__}): {message}"],
            )
        try:
            report = sample.check_completeness()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Completeness check failed for sample %s", ref.encode())
            message = str(exc) or exc.__class__.__name__
            return ValidationResult(
                ref=SampleRefDTO.from_ref(ref),
                ok=False,
                errors=[f"Completeness check failed ({type(exc).__name__}): {message}"],
            )
        ok = isinstance(report, str) and "error" not in report.lower()
        if report and not ok:
            errors.append(report)
        elif report:
            warnings.append(report)
        return ValidationResult(
            ref=SampleRefDTO.from_ref(ref),
            ok=ok,
            warnings=warnings,
            errors=errors,
        )

    # -------------------------------------------------------------- Helpers

    def _dataset_dir(self, dataset_id: str) -> Path:
        if self._datasets_root is None:
            raise FileNotFoundError(
                "No datasets root selected; call set_datasets_root first."
            )
        # Ids may come from the browser: only direct children of the root are
        # datasets. Links are followed, since only the root owner can add them.
        if dataset_id in ("", "..") or Path(dataset_id).name != dataset_id:
            raise ValueError(f"Invalid dataset id: {dataset_id!r}")
        base = self._datasets_root / dataset_id
        if not base.is_dir():
            raise FileNotFoundError(f"Dataset not found: {dataset_id}")
        return base

    def _is_hub_dataset(self, dataset_id: str) -> bool:
        """Return ``True`` when ``dataset_id`` refers to a registered HF repo."""
        return dataset_id in self._hub_repos

    def _open(self, dataset_id: str) -> tuple[dict, dict]:
        """Load (and cache) ``(dataset_dict, converter_dict)`` for a dataset.

        Dispatches between :func:`plaid.storage.init_from_disk` for local
        datasets and :func:`plaid.storage.init_streaming_from_hub` for
        registered Hugging Face Hub repositories.
        """
        self.check_dataset_access(dataset_id)
        store_cache = self._store_cache
        if dataset_id in store_cache:
            return store_cache[dataset_id]
        if self._is_hub_dataset(dataset_id):
            # Deferred import so the module can be loaded without PLAID present.
            from plaid.storage import init_streaming_from_hub  # noqa: PLC0415
            from plaid.utils.cgns_helper import (  # noqa: PLC0415
                update_features_for_CGNS_compatibility,
            )

            features = self._features.get(dataset_id)
            # ``features is None`` means "no filter active" - let PLAID
            # materialise every feature, as before. An *empty* list is
            # a deliberate user choice ("show me only the geometry"):
            # we hand PLAID the union of every constant feature path
            # (so ``init_streaming_from_hub`` keeps the mesh and zone
            # metadata) and nothing else. Passing ``features=[]``
            # directly is not an option because PLAID's ``if features``
            # gate treats empty lists as "unfiltered".
            if features is None:
                datasetdict, converterdict = init_streaming_from_hub(dataset_id)
            else:
                constant_keys, variable_keys = self._load_feature_metadata(dataset_id)
                # When the user explicitly cleared the filter (empty
                # ``features`` list) we still need a valid set of paths
                # to keep the mesh/zones around. We use every constant
                # path EXCEPT the ``Global`` ones: those are gated by
                # the dedicated "Globals" toggle, so an empty selection
                # must not silently re-load them on streaming datasets.
                if features:
                    base_features = list(features)
                else:
                    base_features = [
                        p
                        for p in constant_keys
                        if p != "Global"
                        and p != "Global_times"
                        and not p.startswith("Global/")
                        and not p.startswith("Global_times/")
                    ]
                expanded_features = update_features_for_CGNS_compatibility(
                    base_features, constant_keys, variable_keys
                )
                # The HF streaming reader passes these paths as Parquet
                # ``columns``. Constants are loaded separately from the
                # dataset metadata; they are not Parquet columns. Requesting
                # them here fails only when the first row is fetched.
                from plaid.storage.common.reader import (  # noqa: PLC0415
                    load_infos_from_hub,
                )

                infos = load_infos_from_hub(dataset_id)
                if infos is not None and infos.storage_backend == "hf_datasets":
                    expanded_features = sorted(
                        set(expanded_features) & set(variable_keys)
                    )
                try:
                    datasetdict, converterdict = init_streaming_from_hub(
                        dataset_id, features=expanded_features
                    )
                except KeyError:
                    # ``expanded_features`` is derived from the
                    # dataset-wide metadata union and can therefore name
                    # paths that are not materialised as columns in a
                    # given split's HF table. The HF bridge then raises
                    # ``KeyError("Missing features in hf_dataset: …")``.
                    # Degrade gracefully to an unfiltered stream so the
                    # user still sees the geometry instead of a hard
                    # failure.
                    datasetdict, converterdict = init_streaming_from_hub(dataset_id)
        else:
            # Deferred import so the module can be loaded without PLAID present.
            from plaid.storage import init_from_disk  # noqa: PLC0415

            base = self._dataset_dir(dataset_id)
            datasetdict, converterdict = init_from_disk(str(base))
        # Normalise split-less case to a stable "__default__" key.
        if not datasetdict:
            raise RuntimeError(f"Dataset {dataset_id!r} is empty.")
        store_cache[dataset_id] = (datasetdict, converterdict)
        return datasetdict, converterdict

    def _splits_with_counts(self, dataset_id: str) -> dict[str, int | None]:
        """Return ``{split: len(ds)}``; ``None`` for streaming splits."""
        datasetdict, _ = self._open(dataset_id)
        counts: dict[str, int | None] = {}
        for split, ds in datasetdict.items():
            try:
                counts[split] = len(ds)
            except TypeError:
                counts[split] = None
        return counts

    @staticmethod
    def _load_infos(base: Path) -> dict | None:
        for candidate in (base / "infos.json", base / "infos.yaml", base / "infos.yml"):
            if not candidate.is_file():
                continue
            try:
                text = candidate.read_text()
            except OSError:
                return None
            if candidate.suffix == ".json":
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return None
            try:
                import yaml  # type: ignore  # noqa: PLC0415
            except ImportError:  # pragma: no cover - pyyaml is transitive
                return None
            try:
                return yaml.safe_load(text)
            except yaml.YAMLError:
                return None
        return None

    @staticmethod
    def _time_keys(sample) -> list[float]:
        data = getattr(sample, "data", None)
        if not data:
            return []
        return sorted(float(t) for t in data)

    @staticmethod
    def _describe_tree(sample, times: list[float]):
        """Walk the CGNS tree of the first timestep and return bases, zones, fields."""
        bases: list[str] = []
        zones_by_base: dict[str, list[str]] = {}
        fields_by_base: dict[str, list[str]] = {}
        if not times:
            return bases, zones_by_base, fields_by_base
        tree = sample.data[times[0]]
        # Deferred import - CGNS helpers live inside pyCGNS.
        try:
            from CGNS.PAT import cgnskeywords as CK  # noqa: PLC0415
            from CGNS.PAT import cgnsutils as CU  # noqa: PLC0415
        except ImportError:  # pragma: no cover - defensive
            return bases, zones_by_base, fields_by_base
        for base_node in CU.hasChildType(tree, CK.CGNSBase_ts) or []:
            base_name = str(base_node[0])
            bases.append(base_name)
            zones_by_base[base_name] = []
            field_names: set[str] = set()
            for zone_node in CU.hasChildType(base_node, CK.Zone_ts) or []:
                zones_by_base[base_name].append(str(zone_node[0]))
                for sol_node in CU.hasChildType(zone_node, CK.FlowSolution_ts) or []:
                    for da in CU.hasChildType(sol_node, CK.DataArray_ts) or []:
                        field_names.add(str(da[0]))
            fields_by_base[base_name] = sorted(field_names)
        return bases, zones_by_base, fields_by_base


@lru_cache(maxsize=8)
def _cached_service(root: str) -> PlaidDatasetService:
    return PlaidDatasetService(ViewerConfig(datasets_root=Path(root)))
