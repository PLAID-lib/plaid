"""Trame server for the dataset viewer.

This module builds a self-contained trame application that lets users
browse PLAID datasets and visualize their samples. All UI is exposed as
trame/Vuetify widgets in a side drawer; the 3D view is a VTK *remote*
view (server-side rendering, streamed as images) driven by a lightweight
VTK pipeline (reader -> geometry -> mapper). Remote rendering avoids the
rare vtk.js rendering artefacts observed when geometry with several
disjoint 1D connected components (e.g. VKI-LS59 ``Base_1_2`` with two
airfoil profiles) is streamed to the browser.



Architecture:

- A :class:`PlaidDatasetService` is used to discover datasets and load
  samples.
- A :class:`ParaviewArtifactService` converts a sample to a single CGNS
  file (or ``.cgns.series`` sidecar for time-dependent samples).
- ``vtkCGNSReader`` (optionally wrapped in ``vtkCGNSFileSeriesReader``) feeds
  the VTK pipeline.
- The user can colour the geometry by any point or cell field and
  choose a colormap preset.


The server is started by :mod:`plaid.viewer.cli` but can also be used
as a library.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

from plaid.viewer.models import SampleRef
from plaid.viewer.services import ParaviewArtifactService, PlaidDatasetService
from plaid.viewer.services.plaid_dataset_service import STREAM_CURSOR_ID
from plaid.viewer.trame_app.globals_explorer import register_globals_explorer

# Some of these names are only re-exported for existing importers.
from plaid.viewer.trame_app.globals_helpers import (  # noqa: F401
    _TAB_SYNC_SCRIPT,
    PARALLEL_LINES_MAX_SAMPLES,
    _constraint_ranges,
    _filter_global_names,
    _globals_table_report,
    _label_options,
    _parcoords_selected_rows,
    _plot_blocker,
    _report_blocker,
    _report_columns,
    _scatter_selected_rows,
    _select_filtered_globals,
    _selected_rows_yaml,
    _stream_csv,
    _write_globals_report,
    _write_split_reports,
)
from plaid.viewer.trame_app.layout import build_layout
from plaid.viewer.trame_app.vtk_pipeline import (  # noqa: F401
    _COLORMAPS,
    CONTINUOUS_COLORS,
    ISO_CONTOUR_LEVELS,
    _advance_reader_time,
    _apply_base_selection,
    _build_lut,
    _compute_field_range,
    _disable_bases_on_reader,
    _field_array_options,
    _hide_scalar_bar,
    _install_vtk_log_router,
    _list_point_and_cell_fields,
    _load_reader,
    _reader_bases_and_fields,
    _reroute_c_stderr,
    _resolve_color_limit,
    _resolve_field_selection,
    _show_scalar_bar_for_field,
    _silence_stderr,
    _VtkPipeline,
)

logger = logging.getLogger(__name__)

_RANGE_MODES = ["Dynamic", "Fix", "Grow only"]


def _select_initial_dataset_id(
    configured_id: str | None,
    local_dataset_ids: list[str],
    hub_dataset_ids: list[str],
) -> str | None:
    """Return the startup dataset id for the given discovered datasets.

    A CLI-provided id wins when it exists in either source list. Otherwise the
    viewer keeps its historical default: first local dataset, then first Hub
    dataset, then ``None``.
    """
    if configured_id in (local_dataset_ids + hub_dataset_ids):
        return configured_id
    if local_dataset_ids:
        return local_dataset_ids[0]
    return hub_dataset_ids[0] if hub_dataset_ids else None


def _update_view(server: Any, ctrl: Any) -> None:
    """Push the current VTK frame once the trame protocol is ready.

    ``build_server`` populates the initial state before ``Server.start`` creates
    the wslink protocol. Trame 4 raises ``ValueError`` when a remote-view update
    is requested during that window, whereas the view already schedules its own
    update on ``on_server_ready``.
    """
    if server.protocol:
        ctrl.view_update()


# ---------------------------------------------------------------------------
# Trame server
# ---------------------------------------------------------------------------


def build_server(  # pragma: no cover - trame/VTK UI startup is not CI-headless safe
    dataset_service: PlaidDatasetService,
    artifact_service: ParaviewArtifactService,
) -> Any:
    """Create a configured trame :class:`Server` instance.

    Args:
        dataset_service: Discovers datasets and loads PLAID samples.
        artifact_service: Converts a :class:`SampleRef` to a ParaView-readable
            artifact on disk.

    Returns:
        Server: The configured ``trame.app.Server``. Call
            ``.start(host=..., port=...)`` to run it.
    """
    from trame.app import (
        asynchronous,  # noqa: PLC0415
        get_server,  # noqa: PLC0415
    )

    _install_vtk_log_router()

    server = get_server(client_type="vue3")
    state, ctrl = server.state, server.controller
    # Any client can write to ``state``: handlers read permissions from here, and
    # ``state.allow_*`` only shows or hides controls.
    config = dataset_service._config

    pipeline = _VtkPipeline()
    # Background task handle for the time-series playback loop (see
    # ``_on_playing`` below). Kept here so successive toggles cancel the
    # previous task instead of spawning duplicates.
    play_task: dict[str, object] = {"task": None}
    # One-shot flag raised by ``_apply_features`` so the next
    # ``_refresh_sample_view_impl`` call rebuilds the ParaView artifact
    # from scratch (its on-disk cache key does not include the feature
    # filter, so without this force-refresh the renderer would keep
    # showing the pre-filter CGNS file).
    force_artifact_refresh: dict[str, bool] = {"pending": False}
    # Re-entrancy guard for the (active_base, show_globals) state
    # listener. ``_refresh_sample_view_impl`` re-syncs
    # ``state.active_base`` from the freshly loaded CGNS (e.g. it
    # restores the previous selection when the new sample exposes the
    # same base), and ``_refresh_available_features`` resets it to
    # ``None`` on every dataset switch. Both writes would otherwise
    # re-fire ``_on_user_filter`` and trigger an infinite reload loop.
    suppress_user_filter: dict[str, bool] = {"pending": False}
    # Pre-computed globals descriptors for the active sample, keyed by
    # time value. Built once per selection by ``_refresh_sample_view_impl``
    # so the playback loop in ``_apply_time_step_impl`` can refresh the
    # globals panel via a dict lookup instead of calling
    # ``dataset_service.describe_globals(ref, time=...)`` on every frame.
    # Layout: ``{"static": [...], "by_time": {float: [...]}, "ref": <encoded>}``.
    # ``ref`` lets the playback loop verify the snapshot still matches
    # the active selection (and fall back to the per-frame service call
    # otherwise, e.g. for streaming datasets that share a single ref).
    globals_snapshot: dict[str, object] = {
        "static": [],
        "by_time": {},
        "ref": None,
    }

    with _silence_stderr():
        datasets = dataset_service.list_datasets()
    # Dataset ids are kept in two disjoint lists driven by the
    # Local / Hub tabs so the dropdown always matches the active source
    # (``init_from_disk`` vs ``init_streaming_from_hub``). The UI reads
    # the right list via a ternary expression on ``source_tab``.
    hub_ids_set = set(dataset_service.hub_repos)
    local_dataset_ids = [
        d.dataset_id for d in datasets if d.dataset_id not in hub_ids_set
    ]
    hub_dataset_ids = [d.dataset_id for d in datasets if d.dataset_id in hub_ids_set]
    dataset_ids = local_dataset_ids + hub_dataset_ids

    # --- Default state ----------------------------------------------------
    # Datasets root panel. ``allow_root_change`` gates the UI on the
    # client: when False, the panel is hidden so a public deployment can
    # pin the root from the CLI (``--datasets-root /data
    # --disable-root-change``).
    state.setdefault(
        "datasets_root_text",
        str(dataset_service.datasets_root) if dataset_service.datasets_root else "",
    )
    state.setdefault("allow_root_change", dataset_service._config.allow_root_change)
    state.setdefault("browse_dialog", False)
    state.setdefault("browse_cwd", "")
    state.setdefault("browse_parent", None)
    state.setdefault("browse_entries", [])

    # Hugging Face Hub streaming. ``hub_repos`` mirrors the service state
    # and ``hub_repo_input`` is the text field bound to the "Add hub
    # dataset" panel. Hub datasets are exposed alongside local ones in
    # ``dataset_ids``; the service dispatches to
    # ``plaid.storage.init_streaming_from_hub`` when the selected dataset
    # is a registered repo id.
    state.setdefault("hub_repos", list(dataset_service.hub_repos))
    state.setdefault("hub_repo_input", "")
    # Initial ``dataset_id`` follows the default ``source_tab`` ("local"):
    # pick the first local dataset when any is available, otherwise fall
    # back to the first hub dataset (so a viewer launched with only
    # ``--hub-repo`` still has something selected).
    initial_dataset_id = _select_initial_dataset_id(
        dataset_service._config.initial_dataset_id,
        local_dataset_ids,
        hub_dataset_ids,
    )
    if (
        dataset_service._config.initial_dataset_id is not None
        and initial_dataset_id != dataset_service._config.initial_dataset_id
    ):
        logger.warning(
            "Configured initial dataset %r was not found; falling back to %r",
            dataset_service._config.initial_dataset_id,
            initial_dataset_id,
        )
    if not config.allow_dataset_change:
        dataset_service.pin_dataset(initial_dataset_id or "")
    initial_source_tab = "hub" if initial_dataset_id in hub_dataset_ids else "local"
    state.setdefault(
        "allow_dataset_change", dataset_service._config.allow_dataset_change
    )
    state.setdefault("dataset_id", initial_dataset_id)
    state.setdefault("paraview_status", "")
    # Separate lists per source so the dropdown only shows datasets that
    # match the active tab. ``dataset_ids`` is kept for backwards
    # compatibility (e.g. tests that inspect the full list) but the UI
    # reads from ``local_dataset_ids`` / ``hub_dataset_ids`` directly.
    state.setdefault("local_dataset_ids", local_dataset_ids)
    state.setdefault("hub_dataset_ids", hub_dataset_ids)
    state.setdefault("dataset_ids", dataset_ids)

    state.setdefault("splits", [])
    state.setdefault("split", None)
    state.setdefault("viewer_tab", "sample")
    state.setdefault("explore_splits", [])
    state.setdefault("explore_names", [])
    # Globals checked in the shared selection panel: parallel axes, X/Y/Z
    # choices, the skrub report and the "selected Globals" CSV columns.
    state.setdefault("explore_selected_globals", [])
    state.setdefault("explore_columns_csv_url", "")
    state.setdefault("explore_report_blocker", "")
    state.setdefault("explore_global_filter", "")
    state.setdefault("explore_filtered_names", [])
    state.setdefault("explore_global_filter_error", "")
    state.setdefault("explore_parallel_mode", "parcoords")
    state.setdefault("explore_label_names", [])
    state.setdefault("explore_filtered_label_names", [])
    state.setdefault("explore_plot", "1D")
    state.setdefault("explore_x", None)
    state.setdefault("explore_y", None)
    state.setdefault("explore_z", None)
    state.setdefault("explore_labels", False)
    state.setdefault("explore_label", "sample_id")
    state.setdefault("explore_has_plot", False)
    state.setdefault("explore_status", "Click Extract Globals to load all splits.")
    state.setdefault("explore_time_step", "last")
    state.setdefault("explore_csv_url", "")
    state.setdefault("explore_report_url", "")
    state.setdefault("explore_compare_splits", False)
    state.setdefault("explore_selected_csv_url", "")
    state.setdefault("explore_has_selection", False)
    state.setdefault("explore_selected_count", 0)
    state.setdefault("explore_selected_yaml", "")
    state.setdefault("explore_extracting", False)
    state.setdefault("explore_report_running", False)
    state.setdefault("explore_report_error", "")
    # Plots are only drawn by the "Draw plot" button: any change to the plot
    # configuration clears the current figure instead of redrawing it, so a
    # heavy configuration is never rendered by accident.
    state.setdefault("explore_plot_requested", False)
    state.setdefault("explore_plot_message", "")
    # Active side-panel tab: "local" drives ``datasets_root_text`` and
    # directory browsing, "hub" drives the Hugging Face repo input. When an
    # initial Hub dataset is configured, start on the Hub tab so state and UI
    # remain coherent.
    state.setdefault("source_tab", initial_source_tab)
    state.setdefault("sample_ids", [])
    state.setdefault("sample_id", None)
    state.setdefault("sample_index", 0)
    state.setdefault("sample_count", 0)
    state.setdefault("sample_max_index", 0)
    # Streaming (Hugging Face Hub) navigation. Hub datasets expose
    # ``IterableDataset`` splits without a ``__len__``, so the slider is
    # driven by a forward-only cursor rather than a random-access index
    # list. ``stream_position`` mirrors the service cursor (-1 before any
    # fetch), ``stream_exhausted`` is set when the iterator raises
    # ``StopIteration`` so the slider caps at the last consumed index.
    state.setdefault("is_streaming", False)
    state.setdefault("stream_position", -1)
    state.setdefault("stream_exhausted", False)

    # Feature filtering state. ``available_features`` is the full list of
    # feature paths declared in the dataset metadata (populated whenever
    # ``dataset_id`` changes), ``selected_features`` is the subset the
    # user kept through the checkbox panel. An empty ``selected_features``
    # means "no filter": every feature is loaded (default behaviour).
    state.setdefault("available_features", [])
    state.setdefault("selected_features", [])
    # Primitive boolean mirror of ``len(available_features) > 0``,
    # maintained by ``_refresh_available_features``. It drives the
    # ``v_if`` of the side-drawer "Features" panel: array-based
    # client-side expressions of the form ``(available_features ||
    # []).length > 0`` were observed to stop reactively re-evaluating
    # after recent trame client/server upgrades (trame-server 3.10 ->
    # 3.11, trame-client 3.10 -> 3.12), which made the panel disappear
    # entirely. Boolean state keys round-trip cleanly through every
    # trame client release, so we use this dedicated flag instead.
    state.setdefault("has_features", False)

    state.setdefault("base_options", [])
    # Single active base (exclusive selection). Kept as a list internally
    # so `_apply_base_selection` has a uniform interface, but the UI
    # exposes it as a ``VBtnToggle`` with ``multiple=False``. ``None``
    # is the default after a dataset is selected: the user explicitly
    # picks a base from the toggle, which then drives the filtered
    # sample load through ``_apply_user_filter``.
    state.setdefault("active_base", None)
    # Globals toggle. When ``True``, every PLAID feature path under
    # ``Globals/`` is included in the active feature filter passed to
    # :meth:`PlaidDatasetService.set_features`. Defaults to ``False`` so
    # a freshly selected dataset stays empty until the user opts in
    # (matches the "Pick a Base or enable Globals to load the sample"
    # placeholder shown by ``_refresh_sample_view_impl``).
    state.setdefault("show_globals", False)
    # Cached set of ``Globals/...`` paths for the current dataset,
    # populated by ``_refresh_available_features`` so
    # ``_apply_user_filter`` does not have to re-query the service on
    # every toggle.
    available_globals_paths: dict[str, list[str]] = {"paths": []}
    # Full list of user-visible field paths for the active dataset, kept
    # in a closure so ``_apply_user_filter`` can restrict the visible
    # subset to those declared under the currently-active base. The
    # checkbox panel binds to ``state.available_features`` (the *visible*
    # list); ``all_available_features`` is the un-filtered superset
    # populated once per dataset by ``_refresh_available_features``.
    all_available_features: dict[str, list[str]] = {"paths": []}
    # PLAID globals (``sample.get_global_names`` / ``sample.get_global``)

    # for the current sample, minus the ``IterationValues`` / ``TimeValues``
    # bookkeeping arrays which describe time steps rather than physical
    # scalars.
    state.setdefault("sample_globals", [])
    # Time axis. ``time_values`` mirrors ``sample.get_all_time_values()``
    # and ``time_index`` is the index of the currently displayed step.
    state.setdefault("time_values", [])
    state.setdefault("time_index", 0)
    state.setdefault("time_count", 0)
    state.setdefault("current_time", None)
    state.setdefault("field_options", [])
    state.setdefault("field", None)  # "point:name" or "cell:name"
    state.setdefault("cmap", "viridis")
    state.setdefault("cmaps", _COLORMAPS)
    state.setdefault("show_edges", False)
    state.setdefault("iso_contour", False)
    state.setdefault("field_range", [0.0, 1.0])
    state.setdefault("color_min", 0.0)
    state.setdefault("color_max", 1.0)
    state.setdefault("color_min_mode", "Dynamic")
    state.setdefault("color_max_mode", "Dynamic")
    state.setdefault("color_range_modes", _RANGE_MODES)
    state.setdefault("color_range_error", "")
    color_range_history: dict[str, Any] = {"field": None, "range": None}
    last_color_modes = {"min": "Dynamic", "max": "Dynamic"}
    last_displayed_color_range: dict[str, tuple[object, ...] | None] = {"values": None}
    state.setdefault("status", "Select a dataset to start.")
    # Loading indicator: True while the VTK reader is opening a new sample
    # or advancing to a new time step. Consumed by a ``VProgressLinear`` in
    # the header and an overlay on top of the 3D view.
    state.setdefault("loading", False)
    # Time-series playback controls.
    state.setdefault("playing", False)
    state.setdefault("play_fps", 5)
    state.setdefault("play_loop", True)

    # --- Helpers ----------------------------------------------------------

    def _refresh_splits() -> None:
        if not state.dataset_id:
            state.splits = []
            state.split = None
            # Propagate "no dataset" to sample list + 3D scene so the
            # view does not linger on the last local sample when the
            # user switches to the Hub tab without any registered repo.
            _refresh_samples()
            return

        try:
            with _silence_stderr():
                detail = dataset_service.get_dataset(state.dataset_id)
            splits = list(detail.splits.keys())
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to load dataset: {exc}"
            splits = []
        state.splits = splits
        # Prefer the conventional ``train`` split when the dataset
        # exposes one (case-insensitive match): users overwhelmingly
        # want to start with the training split rather than whichever
        # one happens to come first in the metadata. Fall back to the
        # first split otherwise.
        new_split = None
        if splits:
            train_match = next((s for s in splits if str(s).lower() == "train"), None)
            new_split = train_match if train_match is not None else splits[0]
        # When the new dataset exposes the same first split name as the
        # previous one (e.g. both default to ``train``), ``state.split``
        # does not change and the ``@state.change("split")`` listener is
        # skipped: the sample list would keep pointing at the old dataset.
        # Force a refresh in that case.
        same_split = state.split == new_split
        state.split = new_split
        if same_split:
            _refresh_samples()

    def _empty_vtk_scene() -> None:
        """Detach the current mesh and hide its legend."""
        pipeline.reader = None
        pipeline.mapper.RemoveAllInputConnections(0)
        pipeline.mapper.ScalarVisibilityOff()
        _hide_scalar_bar(pipeline.scalar_bar)

    def _clear_scene(
        status: str | None = None, *, preserve_samples: bool = False
    ) -> None:
        """Empty the VTK view and all sample-related panels.

        Used whenever no sample should be displayed (no dataset
        selected, streaming dataset waiting for the first ``Next``
        click, ...). Keeping this in a single place ensures the 3D
        view never lingers on a stale frame from a previous selection.

        Args:
            status: Optional status message for the empty view.
            preserve_samples: Keep navigation available while the current
                sample has no selected features.

        Returns:
            None.
        """
        _empty_vtk_scene()
        # ``base_options`` is left untouched: it was just populated
        # by ``_refresh_available_features`` from PLAID metadata so
        # the Base toggle stays usable while the scene is empty.
        # Same reasoning for ``active_base``: keep the user's pick
        # so they don't have to re-tick it after every dataset
        # refresh path.
        state.field_options = []
        state.field = None
        state.sample_globals = []
        state.time_values = []
        state.time_count = 0
        state.time_index = 0
        state.current_time = None
        if not preserve_samples:
            state.sample_ids = []
            state.sample_id = None
            state.sample_count = 0
            state.sample_max_index = 0
            state.sample_index = 0
        if status is not None:
            state.status = status
        _update_view(server, ctrl)

    def _refresh_samples() -> None:
        if not state.dataset_id:
            # No dataset selected: clear everything, including the 3D
            # scene. This matters when the user switches to the Hub tab
            # without any registered repo - otherwise the view would
            # keep showing the last local sample.
            state.is_streaming = False
            _clear_scene(status="Select a dataset to start.")
            return

        split_key = state.split
        if split_key == "__default__":
            split_key = None
        # Streaming datasets (HF Hub) are not random-access. The service
        # returns a single synthetic ``SampleRef`` with the
        # ``STREAM_CURSOR_ID`` sentinel per split, and we advance the
        # cursor forward through ``advance_stream_cursor`` as the user
        # moves the slider to the right. The slider exposes indices
        # ``[0 .. cursor_position + 1]`` so the user can still revisit
        # already-fetched samples via the converter cache but never
        # rewind the underlying iterator (which is by construction
        # forward-only).
        try:
            streaming = dataset_service.is_streaming(state.dataset_id)
        except Exception:  # noqa: BLE001
            streaming = False
        state.is_streaming = streaming
        if streaming:
            # Reset the cursor so each (dataset, split) selection starts
            # at the first available sample regardless of previous state.
            try:
                dataset_service.reset_stream_cursor(state.dataset_id, split_key)
            except Exception as exc:  # noqa: BLE001
                state.status = f"Failed to reset stream cursor: {exc}"
                return
            state.stream_position = -1
            state.stream_exhausted = False
            state.sample_ids = []
            state.sample_count = 0
            state.sample_max_index = 0
            state.sample_index = 0
            # No sample has been fetched yet: the status bar invites the
            # user to click "Next" to consume the first element of the
            # stream. ``sample_id`` stays ``None`` so ``_refresh_sample_view``
            # short-circuits until the cursor has actually advanced.
            state.sample_id = None
            # Clear the VTK scene so the 3D view is empty while waiting
            # for the first ``Next`` click. Without this, switching back
            # to the Hub tab would still show the mesh of the previously
            # loaded local dataset (or the previous streaming sample),
            # which is confusing since no hub sample has been fetched yet.
            _empty_vtk_scene()
            # Keep the metadata-derived bases and the user's selection.
            # Selecting a base refreshes this stream, so clearing either
            # here would prevent the user from loading its mesh with Next.
            state.field_options = []
            state.field = None
            state.sample_globals = []
            state.time_values = []
            state.time_count = 0
            state.time_index = 0
            state.current_time = None
            _update_view(server, ctrl)
            state.status = "Streaming: click Next to fetch the first sample."
            return

        try:
            with _silence_stderr():
                refs = dataset_service.list_samples(state.dataset_id)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to list samples: {exc}"
            refs = []
        ids = [r.sample_id for r in refs if r.split == split_key]
        state.sample_ids = ids
        state.sample_count = len(ids)
        state.sample_max_index = max(0, len(ids) - 1)
        state.sample_index = 0
        new_sample_id = ids[0] if ids else None
        # Switching dataset/split may leave ``state.sample_id`` unchanged
        # (e.g. both new and old first sample are "0"); in that case the
        # ``@state.change("sample_id")`` hook would not fire and the 3D
        # view would keep the previous sample. Force a refresh whenever
        # the sample id is the same but the dataset/split context changed.
        same_id = state.sample_id == new_sample_id
        state.sample_id = new_sample_id
        if same_id and new_sample_id is not None:
            _refresh_sample_view()

    def _refresh_field_options() -> None:
        """Restrict the field dropdown to arrays present in the active base.

        ``_list_point_and_cell_fields`` walks the reader's current output,
        which reflects the currently enabled base selection, so fields
        belonging to unselected bases are hidden.
        """
        if pipeline.reader is None:
            state.field_options = []
            state.field = None
            return
        points, cells = _list_point_and_cell_fields(pipeline.reader.GetOutput())
        options = [f"point:{n}" for n in points] + [f"cell:{n}" for n in cells]
        state.field_options = options
        # Preserve the previously selected field if it is still available.
        if state.field not in options:
            state.field = options[0] if options else None

    def _refresh_sample_view() -> None:
        """Reload the current sample and refresh the full UI state.

        The call is intentionally synchronous: trame schedules state
        broadcasts after the callback returns, so we rely on the
        ``VProgressLinear`` shown while ``state.loading`` is True to
        indicate activity. A previous async variant that ran the VTK work
        in an executor caused the viewer to appear frozen, so we keep the
        simple blocking flow and just expose ``state.loading`` for visual
        feedback.
        """
        if not (state.dataset_id and state.sample_id is not None):
            return
        state.loading = True
        try:
            _refresh_sample_view_impl()
        finally:
            state.loading = False

    def _refresh_sample_view_impl() -> None:
        split = state.split if state.split != "__default__" else None
        ref = SampleRef(
            dataset_id=state.dataset_id,
            split=split,
            sample_id=str(state.sample_id),
        )

        # Active feature filter is an *explicit empty list* ("show
        # nothing yet"). This is the default state right after a dataset
        # is selected (see ``_refresh_available_features``) and after
        # the user has hit "Clear" in the feature panel without ticking
        # anything else. We deliberately skip the whole sample-loading +
        # artifact build pipeline so the user does not pay for an
        # implicit "load everything" the first time they open a dataset
        # (which used to be very expensive on the zarr backend). The
        # canvas is left empty until the user opts in by ticking a
        # ``Base_X_Y`` and/or a field path.
        try:
            current_features = dataset_service.get_features(state.dataset_id)
        except Exception:  # noqa: BLE001
            current_features = None
        if current_features is not None and len(current_features) == 0:
            _clear_scene(
                status="Pick a Base or enable Globals to load the sample",
                preserve_samples=True,
            )
            return

        # "Globals only" mode: the user enabled the Globals toggle but
        # has not picked a base. We still need to surface the sample's
        # globals at the bottom of the drawer (and let the user navigate
        # samples / time steps), but the 3D scene must stay empty - the
        # globals are sample-level scalars and have no mesh support to
        # render. We therefore skip the entire ParaView artifact build
        # + VTK rendering path and only refresh the time axis + globals
        # panel below.
        globals_only = bool(state.show_globals) and not state.active_base

        # Refresh time axis + globals panel (independent of VTK rendering).
        # PLAID's CGNS loading (pyCGNS / CHLone) writes low-level HDF5
        # warnings such as "Mismatch in number of children and child IDs
        # read" directly to stderr. Wrap every call that can trigger a
        # CGNS read with ``_silence_stderr`` so the server console stays
        # clean.
        try:
            with _silence_stderr():
                times = dataset_service.list_time_values(ref)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to list time values: %s", exc)
            times = []
        previous_time = state.current_time
        state.time_values = times
        state.time_count = len(times)
        # Prefer the same physical time across samples. If the new sample
        # has a different time axis, use its closest available step.
        index = (
            min(range(len(times)), key=lambda i: abs(times[i] - previous_time))
            if times and previous_time is not None
            else 0
        )
        state.time_index = index
        state.current_time = times[index] if times else None
        # Pre-compute the globals descriptors for *every* timestep of
        # the sample and stash them in ``globals_snapshot``. The
        # playback loop in ``_apply_time_step_impl`` then refreshes the
        # globals panel by indexing into this dict instead of issuing a
        # fresh ``describe_globals`` call (which, on backends that
        # bypass the LRU sample cache, would otherwise re-decode the
        # PLAID sample on every frame). For streaming datasets the
        # snapshot is left empty: the per-record sample object is
        # rebuilt on every cursor advance, so a per-time snapshot is
        # meaningless and the loop falls back to the per-frame service
        # call (which is fine because streaming is never used with
        # multi-timestep playback in the same record).
        ref_key = ref.encode()
        if state.is_streaming:
            globals_snapshot["static"] = []
            globals_snapshot["by_time"] = {}
            globals_snapshot["ref"] = None
        else:
            try:
                with _silence_stderr():
                    static, by_time = dataset_service.describe_globals_all_times(ref)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to pre-compute globals snapshot: %s", exc)
                static, by_time = [], {}
            globals_snapshot["static"] = static
            globals_snapshot["by_time"] = by_time
            globals_snapshot["ref"] = ref_key
        # Show the globals matching the initial time step (or the
        # static fallback when no time axis is available).
        if globals_snapshot["ref"] == ref_key:
            by_time = globals_snapshot["by_time"]
            if state.current_time is not None and float(state.current_time) in by_time:
                state.sample_globals = by_time[float(state.current_time)]
            else:
                state.sample_globals = globals_snapshot["static"]
        else:
            try:
                with _silence_stderr():
                    state.sample_globals = dataset_service.describe_globals(
                        ref, time=state.current_time
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to describe globals: %s", exc)
                state.sample_globals = []
        if globals_only:
            # The user only enabled the Globals toggle: clear the 3D
            # scene (no mesh to render) but keep the time axis and
            # globals panel populated above. The status bar gives a
            # contextual hint so the user understands why the view is
            # empty.
            _empty_vtk_scene()
            state.field_options = []
            state.field = None
            state.status = "Globals only: pick a Base to load the geometrical support."
            _update_view(server, ctrl)
            return

        try:
            # Streaming samples all share the same ``SampleRef`` (the
            # ``STREAM_CURSOR_ID`` sentinel) and would therefore hit the
            # paraview artifact cache on every Next click, returning the
            # first consumed sample forever. ``force=True`` tells
            # ``ensure_artifact`` to rebuild the on-disk CGNS from the
            # freshly advanced stream cursor instead.
            #
            # Disk datasets additionally set ``force_artifact_refresh``
            # after the user applies a new feature filter: the artifact
            # cache key is derived from ``SampleRef`` alone (no feature
            # list), so without forcing a rebuild the renderer would
            # keep displaying the pre-filter CGNS file.
            force = state.is_streaming or force_artifact_refresh["pending"]
            force_artifact_refresh["pending"] = False
            with _silence_stderr():
                artifact = artifact_service.ensure_artifact(ref, force=force)
            pipeline.load(artifact.cgns_path)
            if pipeline.reader is None:
                raise RuntimeError("VTK reader was not initialised")
            # Disable zone-less bases *before* the reader's first Update()
            # so ``vtkCGNSReader`` does not log ``No zones in base ...``
            # warnings for auxiliary bases like ``Global``.
            try:
                with _silence_stderr():
                    non_visual_names = list(
                        dataset_service.describe_non_visual_bases(ref).keys()
                    )
            except Exception:  # noqa: BLE001
                non_visual_names = []
            if non_visual_names:
                _disable_bases_on_reader(pipeline.reader, non_visual_names)
            if state.current_time is not None:
                _advance_reader_time(pipeline.reader, float(state.current_time))
            with _silence_stderr():
                pipeline.reader.Update()
            bases, _points, _cells = _reader_bases_and_fields(pipeline.reader)
            non_visual_set = set(non_visual_names)
            # The ``Global`` CGNS base is a PLAID bookkeeping base used to
            # store sample-level metadata (scalar inputs/outputs, time
            # values, ...). It is surfaced separately in the "Globals"
            # panel of the drawer and should never appear alongside the
            # ``Base_<topo_dim>_<geom_dim>`` rendering bases in the base
            # toggle: selecting it would hide every ``Base_x_y`` base and
            # leave the 3D view empty.
            visual_bases = [
                name
                for name in bases
                if name not in non_visual_set and name != "Global"
            ]
            state.base_options = visual_bases

            # Preserve the user's base selection across samples when the
            # same base still exists; otherwise fall back to the first
            # renderable base.
            # Re-syncing ``state.active_base`` from the freshly-loaded
            # CGNS would otherwise re-fire the ``_on_user_filter``
            # listener and trigger another sample reload (the user did
            # not change their pick). Suppress the listener for the
            # duration of the assignment.
            # Preserve the user's pick verbatim. We deliberately do NOT
            # auto-fallback to ``visual_bases[0]`` when ``previous`` is
            # ``None`` or absent from the freshly loaded CGNS: doing so
            # would silently re-toggle a base whenever the user flips
            # the Globals switch (the load triggered by the toggle ends
            # up here, with ``active_base=None``, and would clobber the
            # toggle state). Letting ``new_active`` stay ``None`` keeps
            # the Base toggle visually untouched; the VTK renderer then
            # simply has no base enabled, which matches the
            # "Globals only" intent.
            previous = state.active_base
            new_active = previous if previous in visual_bases else None
            if new_active != previous:
                suppress_user_filter["pending"] = True
                try:
                    state.active_base = new_active
                finally:
                    suppress_user_filter["pending"] = False
            if state.active_base is not None:
                _apply_base_selection(pipeline.reader, [state.active_base])
            _refresh_field_options()
            # For streaming datasets the sentinel ``cursor`` sample id
            # would look like ``hub:repo:split:cursor``; replace it with
            # a 0-based step counter that is meaningful to the user.
            if state.is_streaming:
                state.status = (
                    f"Loaded streaming sample #{state.stream_position} "
                    f"from {state.dataset_id}"
                    + (f" / {state.split}" if state.split else "")
                )
            else:
                state.status = f"Loaded sample {ref.encode()}"
            _apply_pipeline(reset_camera=not pipeline.camera_initialized)
        except Exception as exc:  # noqa: BLE001
            # "Missing features" errors bubble up from the PLAID converter
            # when a feature path selected by the user does not exist in
            # the current split's schema (constant/variable features are
            # declared per-split). The raw exception dumps the full list
            # of missing paths, which is both noisy and unactionable in
            # the viewer. We shorten it to a hint that the user should
            # check the split-specific availability of the filter.
            #
            # Always log the full traceback to the server log so that an
            # otherwise opaque ``Failed to load sample:`` message in the
            # UI status bar (e.g. when the underlying exception has an
            # empty ``str(exc)``, as happens with some VTK/CGNS errors)
            # can still be diagnosed from the terminal.
            logger.exception("Failed to load sample %s", ref.encode())
            message = str(exc) or exc.__class__.__name__
            if "Missing features" in message:
                state.status = (
                    "Failed to load sample: Missing features in dataset, check split"
                )
            else:
                state.status = (
                    f"Failed to load sample ({type(exc).__name__}): {message}"
                )

    def _apply_pipeline(*, reset_camera: bool = False) -> None:
        """Rebuild the VTK pipeline and push the result to the client.

        With ``VtkRemoteView`` the VTK camera lives on the server, so
        resetting it server-side and calling ``ctrl.view_update`` is
        sufficient: the next rendered frame sent to the browser already
        reflects the default orientation and reframed bounds.
        """
        if pipeline.reader is None:
            return
        association = "point"
        name: str | None = None
        if state.field:
            association, name = state.field.split(":", 1)
        if name is not None:
            field_range = _compute_field_range(
                pipeline.reader.GetOutput(), name, association
            )
            if color_range_history["field"] != state.field:
                color_range_history["field"] = state.field
                color_range_history["range"] = None
                # A fixed value belongs to the user; the other modes begin
                # afresh when changing to a field with different units.
                if state.color_min_mode != "Fix":
                    state.color_min = field_range[0]
                if state.color_max_mode != "Fix":
                    state.color_max = field_range[1]
            previous = color_range_history["range"]
            # Switching to Grow only starts at the currently displayed
            # limit; switching from Fix to Dynamic ignores that fixed value.
            try:
                min_previous = (
                    float(state.color_min)
                    if state.color_min_mode == "Grow only"
                    and last_color_modes["min"] != "Grow only"
                    and previous is not None
                    else previous[0]
                    if previous
                    else None
                )
                max_previous = (
                    float(state.color_max)
                    if state.color_max_mode == "Grow only"
                    and last_color_modes["max"] != "Grow only"
                    and previous is not None
                    else previous[1]
                    if previous
                    else None
                )
                lo = _resolve_color_limit(
                    state.color_min_mode,
                    field_range[0],
                    state.color_min,
                    min_previous,
                    is_min=True,
                )
                hi = _resolve_color_limit(
                    state.color_max_mode,
                    field_range[1],
                    state.color_max,
                    max_previous,
                    is_min=False,
                )
                if lo >= hi:
                    raise ValueError("Color Min must be less than Color Max")
            except ValueError as exc:
                state.color_range_error = str(exc)
                if previous is None:
                    lo, hi = field_range
                else:
                    lo, hi = previous
                # Keep the user's input while editing (including intermediate
                # text such as "-"), without applying it to the VTK scale.
                last_displayed_color_range["values"] = (
                    state.color_min,
                    state.color_max,
                    state.color_min_mode,
                    state.color_max_mode,
                )
            else:
                state.color_range_error = ""
                color_range_history["range"] = (lo, hi)
                last_color_modes["min"] = state.color_min_mode
                last_color_modes["max"] = state.color_max_mode
                state.color_min = lo
                state.color_max = hi
                last_displayed_color_range["values"] = (
                    lo,
                    hi,
                    state.color_min_mode,
                    state.color_max_mode,
                )
            state.field_range = [lo, hi]
        else:
            lo, hi = state.field_range
        pipeline.update(
            field=name,
            association=association,
            cmap=state.cmap,
            show_edges=bool(state.show_edges),
            color_range=(lo, hi),
            iso_contour=bool(state.iso_contour),
        )
        if reset_camera:
            pipeline.reset_camera()
        _update_view(server, ctrl)

    # --- State change handlers -------------------------------------------

    def _refresh_available_features() -> None:
        """Populate ``available_features`` and ``selected_features`` from PLAID.

        Called whenever the active ``dataset_id`` changes so the feature
        checkbox panel in the drawer reflects what the current dataset
        actually exposes. Errors during metadata loading (missing
        ``variable_schema.yaml`` on non-PLAID directories, network
        failures for Hub datasets, ...) are caught and logged: the panel
        is simply emptied in that case.
        """
        if not state.dataset_id:
            state.available_features = []
            state.selected_features = []
            state.has_features = False
            return
        try:
            with _silence_stderr():
                available = dataset_service.list_available_features(state.dataset_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to list features: %s", exc)
            state.available_features = []
            state.selected_features = []
            state.has_features = False
            return
        # Store the full superset in the closure-local cache so
        # ``_apply_user_filter`` can compute the per-base intersection
        # without re-querying the service. ``state.available_features``
        # itself is left empty until the user picks a base or enables
        # the Globals toggle: the checkbox panel then shows only the
        # field paths that actually belong to the active base (or the
        # globals when toggled on).
        all_available_features["paths"] = list(available)
        # Pre-populate the Base toggle options and the cached list of
        # ``Globals/...`` feature paths from PLAID metadata so the
        # Base / Globals controls in the drawer are usable *before*
        # any sample has been loaded. The user picks a base (or flips
        # the Globals switch); the new ``_apply_user_filter`` handler
        # then translates that choice into a concrete
        # :meth:`PlaidDatasetService.set_features` call which drives
        # the actual sample load.
        try:
            with _silence_stderr():
                state.base_options = dataset_service.list_available_bases(
                    state.dataset_id
                )
                available_globals_paths["paths"] = dataset_service.list_globals_paths(
                    state.dataset_id
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to list bases / globals: %s", exc)
            state.base_options = []
            available_globals_paths["paths"] = []
        # Reset both controls to "off" so a freshly selected dataset
        # never triggers an implicit load. The empty filter pushed
        # below makes ``_refresh_sample_view_impl`` short-circuit and
        # display the placeholder hint until the user opts in. The
        # suppression guard prevents these writes from re-firing
        # ``_on_user_filter`` (which would push another empty filter
        # in a tight loop).
        suppress_user_filter["pending"] = True
        try:
            state.active_base = None
            state.show_globals = False
        finally:
            suppress_user_filter["pending"] = False
        # Default policy on dataset (re)selection: start with an EMPTY
        # filter, not "no filter". An empty filter means
        # ``_refresh_sample_view_impl`` short-circuits with the
        # placeholder "Pick a Base or enable Globals to load the
        # sample" hint. This avoids loading the whole dataset (all
        # bases, all fields) the very first time the user opens it -
        # which used to be especially expensive on the zarr backend.
        try:
            with _silence_stderr():
                dataset_service.set_features(state.dataset_id, [])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialise empty feature filter: %s", exc)
        state.selected_features = []
        # The side-drawer "Features" panel uses ``v_if=("!is_streaming
        # && has_features",)`` instead of reading
        # ``available_features.length`` directly: across recent trame
        # client/server upgrades (notably trame-server 3.10 -> 3.11
        # combined with the trame-client 3.12 Vue 3 bundle), array-based
        # ``v_if`` expressions stopped reactively re-evaluating when the
        # underlying list state was reassigned, so the panel never
        # appeared. Driving the panel from a primitive boolean state
        # variable is robust to that change because boolean state keys
        # are tracked uniformly by every trame client release.
        state.has_features = bool(available)

    @ctrl.set("apply_features")
    def _apply_features() -> None:
        """Push ``selected_features`` to the service and reload the sample.

        The selection is forwarded verbatim to
        :meth:`PlaidDatasetService.set_features`. In particular an
        empty list is kept empty (not converted to ``None``): the user
        then sees a sample that only contains the auto-injected non-field
        paths (globals, mesh coordinates, ...), which removes every
        coloured array from the 3D view. To restore the full dataset
        the user can click the "Load all" shortcut or re-check every
        feature manually.
        """
        if not state.dataset_id:
            return
        # The "Pre-select browsable field features" panel only carries
        # the user's *field* picks. To produce a coherent feature list
        # for :meth:`set_features` we re-augment it with:
        #  * the geometrical support of the active base (mesh
        #    coordinates, connectivities, ``_times`` bookkeeping...)
        #    so the 3D scene actually renders something;
        #  * every ``Globals/...`` path when the Globals switch is on
        #    so the descriptor list at the bottom of the drawer stays
        #    populated alongside the field selection.
        # Without this, ticking a field while Globals was on would
        # quietly drop the globals from the loaded sample (the panel
        # would disappear) and ticking a field with no base picked
        # would load fields without their mesh support.
        selected = list(state.selected_features or [])
        features: list[str] = list(selected)
        if state.active_base:
            try:
                with _silence_stderr():
                    base_paths = dataset_service.list_base_paths(
                        state.dataset_id, state.active_base
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to expand base %s: %s", state.active_base, exc)
                base_paths = []
            all_field_paths = set(all_available_features.get("paths", []))
            forbidden = all_field_paths | {f"{p}_times" for p in all_field_paths}
            # Re-include selected fields' ``_times`` companions when
            # they exist in the dataset (PLAID flat-dict layout pairs
            # ``F`` with ``F_times`` for time-dependent fields).
            kept_times = {
                f"{p}_times" for p in selected if f"{p}_times" not in selected
            }
            features.extend(
                p for p in base_paths if p not in forbidden or p in kept_times
            )
        if state.show_globals:
            features.extend(available_globals_paths.get("paths", []))
        # De-duplicate while preserving order.
        seen: set[str] = set()
        features = [p for p in features if not (p in seen or seen.add(p))]
        try:
            with _silence_stderr():
                # Pass the list unconditionally: ``None`` means "no
                # filter at all" and is reserved for the initial state /
                # explicit reset via :meth:`PlaidDatasetService.set_features`.
                dataset_service.set_features(state.dataset_id, features)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to set features: {exc}"
            return
        # Changing the feature filter invalidates the in-memory store
        # cache (for streaming datasets, the iterator is rebuilt) and
        # any cached paraview artifact for this dataset. The simplest
        # way to propagate the change to the view is to run the full
        # split/sample refresh cascade. For streams this deliberately
        # clears the old mesh and cursor: the next click fetches the
        # first record with the newly selected fields.
        state.status = (
            f"Applied feature filter ({len(features)} selected)."
            if features
            else "Feature filter cleared (no field loaded)."
        )
        # Force the next ``ensure_artifact`` call to rebuild the CGNS
        # file; otherwise the cache would still return the pre-filter
        # artifact and the renderer's field list would not change.
        force_artifact_refresh["pending"] = True
        _refresh_samples()

    @ctrl.set("clear_features")
    def _clear_features() -> None:
        """Clear the feature selection.

        After calling this, the sample contains only the auto-injected
        non-field paths (globals, coordinates, connectivities) so the
        3D view shows the mesh with no coloured field. Use the
        top-level "Load all" shortcut to restore every feature.
        """
        state.selected_features = []
        _apply_features()

    @ctrl.set("select_all_features")
    def _select_all_features() -> None:
        """Select every available feature and apply the filter.

        Used by the top-level "Load all" shortcut button so the user
        can restore the full-dataset view in a single click without
        having to open the checkbox panel. Internally this is
        equivalent to clearing the filter (an empty / full selection
        both load every feature once non-field paths are re-injected
        by :meth:`PlaidDatasetService.set_features`), but reflecting
        the selection in the checkboxes gives clearer visual feedback.
        """
        state.selected_features = list(state.available_features or [])
        _apply_features()

    @state.change("dataset_id")
    def _on_dataset(**_: object) -> None:
        pinned = dataset_service.pinned_dataset_id
        if pinned is not None and (state.dataset_id or "") != pinned:
            # Changed by a client: restoring it calls this listener again.
            state.dataset_id = pinned or None
            return
        state.paraview_status = ""
        _discard_globals()
        state.explore_global_filter = ""
        state.explore_global_filter_error = ""
        _refresh_available_features()
        _refresh_splits()

    explorer, _discard_globals = register_globals_explorer(
        server, dataset_service, artifact_service._cache_root
    )

    @state.change("viewer_tab")
    def _on_viewer_tab(**_: object) -> None:
        """Push a fresh VTK frame when the sample panel becomes visible."""
        if state.viewer_tab == "sample":
            _update_view(server, ctrl)

    @state.change("source_tab")
    def _on_source_tab(**_: object) -> None:
        """Switch ``dataset_id`` to the first entry of the active source.

        The dropdown's ``items`` binding filters by ``source_tab`` on the
        client, but the currently selected ``dataset_id`` may belong to
        the other source and would then display as a stale selection. We
        proactively pick the first id from the active list (or ``None``
        when empty) so the dropdown always reflects the active tab.
        """
        if not config.allow_dataset_change:
            return
        active_ids = (
            list(state.hub_dataset_ids or [])
            if state.source_tab == "hub"
            else list(state.local_dataset_ids or [])
        )
        new_id = active_ids[0] if active_ids else None
        if state.dataset_id == new_id:
            # ``@state.change('dataset_id')`` would not fire; refresh
            # splits explicitly so the split dropdown and sample list
            # stay coherent with the active tab.
            _refresh_splits()
        else:
            state.dataset_id = new_id

    @state.change("split")
    def _on_split(**_: object) -> None:
        # Clear the active feature selection on every split switch so
        # the user starts from a predictable, lightweight state: only
        # the geometric supports (mesh coordinates, connectivities,
        # globals, ...) associated with the split's available features
        # are loaded, and no field is coloured in the 3D view. This
        # avoids "Missing features in dataset, check split" errors when
        # the previously-selected fields do not exist in the new split,
        # and lets the user opt-in to specific fields through the
        # checkbox panel. ``_apply_features`` triggers ``_refresh_samples``
        # under the hood, so we do not need to call it again here.
        #
        # Streaming (Hugging Face Hub) datasets are handled differently:
        # they typically expose a single default split, so the multi-
        # split "Missing features" issue does not apply. Pushing an
        # empty feature filter through ``set_features`` would invalidate
        # the store cache and force :meth:`_open` to re-instantiate the
        # streaming iterator with an ``update_features_for_CGNS_compatibility``
        # expansion derived from the dataset-wide metadata union, which
        # may not match the hub split's actual schema and ends up
        # loading the wrong feature catalogue. We therefore skip the
        # auto-clear for streaming datasets and let the user apply
        # filters explicitly through the checkbox panel.
        if not state.dataset_id:
            _refresh_samples()
            return
        try:
            streaming = dataset_service.is_streaming(state.dataset_id)
        except Exception:  # noqa: BLE001
            streaming = False
        if streaming:
            _refresh_samples()
            return
        # Mirror the dataset-switch reset: untoggle the active base and
        # the Globals switch so the new split starts blank with the
        # "Pick a Base or enable Globals to load the sample" hint.
        # Without this, ``state.active_base`` would still point at the
        # previous split's pick (which may not even exist in the new
        # split) and silently re-trigger ``_apply_user_filter`` with a
        # stale base name. ``suppress_user_filter`` prevents that
        # listener from racing with the explicit ``_apply_features``
        # call below.
        suppress_user_filter["pending"] = True
        try:
            state.active_base = None
            state.show_globals = False
        finally:
            suppress_user_filter["pending"] = False
        state.selected_features = []
        _apply_features()

    @state.change("sample_index")
    def _on_sample_index(**_: object) -> None:
        try:
            idx = int(state.sample_index)
        except (TypeError, ValueError):
            idx = 0
        # Streaming datasets: drive the forward-only cursor. The slider's
        # maximum (``sample_count - 1``) always matches the most recent
        # position the user has reached, so a right-arrow press grows the
        # cursor by exactly one step; when the stream is exhausted the
        # index is clamped back to the last valid position.
        if state.is_streaming:
            if state.dataset_id is None:
                return
            split = state.split if state.split != "__default__" else None
            position = int(state.stream_position)
            if idx <= position:
                # Already-visited step: a streaming iterator cannot be
                # rewound, so the view keeps the most recently fetched
                # sample. We simply update the slider label.
                state.sample_index = max(0, position)
                return
            # Advance the cursor step-by-step until it matches ``idx``
            # (the slider can only advance by one in normal use, but we
            # stay robust to multi-step jumps).
            while int(state.stream_position) < idx:
                try:
                    dataset_service.advance_stream_cursor(state.dataset_id, split)
                except StopIteration:
                    state.stream_exhausted = True
                    # Clamp back to the last fetched position.
                    state.sample_index = max(0, int(state.stream_position))
                    state.status = "Stream exhausted."
                    return
                state.stream_position = int(state.stream_position) + 1
            # Grow the slider's reachable range by one so the user can
            # fetch the next sample on the next right-arrow press.
            state.sample_count = int(state.stream_position) + 2
            state.sample_max_index = int(state.stream_position) + 1
            state.sample_id = "cursor"
            # ``sample_id`` did not actually change ("cursor" both times),
            # so the ``@state.change("sample_id")`` listener is skipped.
            # Force a refresh explicitly.
            _refresh_sample_view()
            return
        ids = list(state.sample_ids or [])
        if not ids:
            state.sample_index = 0
            state.sample_id = None
            return
        idx = max(0, min(idx, len(ids) - 1))
        if state.sample_index != idx:
            state.sample_index = idx
        state.sample_id = ids[idx]

    @state.change("sample_id")
    def _on_sample(**_: object) -> None:
        _refresh_sample_view()

    def _apply_time_step_impl() -> None:
        """Synchronous work behind a time-axis update.

        Pushes the selected time step into the VTK pipeline and refreshes
        the globals panel for the new time. Both are safe to call at
        playback rates now that ``_on_time_index`` short-circuits during
        playback, so the loop only performs one VTK update and one
        globals read per frame.
        """
        if pipeline.reader is not None and state.current_time is not None:
            _advance_reader_time(pipeline.reader, float(state.current_time))
            _apply_pipeline()
        if state.dataset_id and state.sample_id is not None:
            split = state.split if state.split != "__default__" else None
            ref = SampleRef(
                dataset_id=state.dataset_id,
                split=split,
                sample_id=str(state.sample_id),
            )
            ref_key = ref.encode()
            # Fast path: index into the pre-built snapshot. ``ref_key``
            # guards against stale snapshots (e.g. the user changed
            # sample mid-playback so the loop still has the previous
            # ``ref`` in scope but the snapshot has not been rebuilt
            # yet) and against streaming datasets, which never populate
            # the snapshot. When the guard fails, we fall back to the
            # original per-frame service call.
            current_time = state.current_time
            if (
                globals_snapshot["ref"] == ref_key
                and current_time is not None
                and float(current_time) in globals_snapshot["by_time"]
            ):
                state.sample_globals = globals_snapshot["by_time"][float(current_time)]
            elif globals_snapshot["ref"] == ref_key and current_time is None:
                state.sample_globals = globals_snapshot["static"]
            else:
                try:
                    with _silence_stderr():
                        state.sample_globals = dataset_service.describe_globals(
                            ref, time=current_time
                        )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to describe globals: %s", exc)

    @state.change("time_index")
    def _on_time_index(**_: object) -> None:
        times = list(state.time_values or [])
        if not times:
            state.current_time = None
            return
        try:
            idx = int(state.time_index)
        except (TypeError, ValueError):
            idx = 0
        idx = max(0, min(idx, len(times) - 1))
        state.current_time = times[idx]
        # During playback the loop (``_play_loop``) already advances the
        # time step itself; without this short-circuit the listener
        # would run a second ``_apply_time_step_impl`` per frame (double
        # VTK update + double PLAID read), which saturates the trame
        # WebSocket and stalls playback.
        if state.playing:
            return
        state.loading = True
        try:
            _apply_time_step_impl()
        finally:
            state.loading = False

    async def _play_loop() -> None:
        """Advance ``time_index`` at ``play_fps`` while ``playing`` is True.

        The loop directly updates ``time_index``, ``current_time`` and
        runs the VTK time-step update synchronously (the VTK calls are
        fast enough for typical CFD meshes). Relying on the
        ``@state.change("time_index")`` listener was unreliable because
        trame dispatches it asynchronously, so the playback could end
        before the last frame was actually rendered.

        When the end of the time axis is reached, the loop either wraps
        around (``play_loop=True``) or stops playback
        (``play_loop=False``). The loop exits cleanly on
        :class:`asyncio.CancelledError` so the Stop button can cancel the
        task immediately.
        """
        try:
            while state.playing:
                count = int(state.time_count or 0)
                if count <= 1:
                    with state:
                        state.playing = False
                    break
                nxt = int(state.time_index or 0) + 1
                if nxt >= count:
                    if state.play_loop:
                        nxt = 0
                    else:
                        with state:
                            state.playing = False
                        break
                times = list(state.time_values or [])
                # Trame state mutations inside an asyncio task must be
                # wrapped in ``with state:`` for the ``@state.change``
                # handlers to actually fire and for the client to receive
                # the broadcast. Without this block, the slider / time
                # label on the client do not update during playback.
                with state:
                    state.time_index = nxt
                    state.current_time = times[nxt] if nxt < len(times) else None
                _apply_time_step_impl()
                fps = max(1, int(state.play_fps or 1))
                await asyncio.sleep(1.0 / fps)
        except asyncio.CancelledError:
            # Expected when playback is stopped or restarted: allow task to exit silently.
            return

    @state.change("playing")
    def _on_playing(**_: object) -> None:
        existing = play_task.get("task")
        if existing is not None and not existing.done():  # type: ignore[union-attr]
            existing.cancel()  # type: ignore[union-attr]
            play_task["task"] = None
        if state.playing and int(state.time_count or 0) > 1:
            play_task["task"] = asynchronous.create_task(_play_loop())

    @ctrl.set("toggle_play")
    def _toggle_play() -> None:
        state.playing = not bool(state.playing)

    @ctrl.set("stop_playback")
    def _stop_playback() -> None:
        """Stop playback and reset the time axis back to the first step.

        Using a controller callback is more robust than the inline
        ``click="playing = false; time_index = 0"`` expression: if the
        slider is already at index 0 the client-side assignment is a
        no-op and no ``@state.change("time_index")`` listener runs, so
        the VTK view would keep showing the last-played frame. Here we
        always force a refresh by calling ``_apply_time_step_impl``.
        """
        state.playing = False
        times = list(state.time_values or [])
        state.time_index = 0
        state.current_time = times[0] if times else None
        state.loading = True
        try:
            _apply_time_step_impl()
        finally:
            state.loading = False

    def _apply_user_filter() -> None:
        """Translate (active_base, show_globals) into a feature filter.

        Central handler that drives sample loading after a dataset is
        selected. We build a feature list from the current ``active_base``
        and ``show_globals`` flags, push it to
        :meth:`PlaidDatasetService.set_features`, and trigger the usual
        ``_refresh_samples`` cascade. An empty resulting filter leaves
        the scene blank with the placeholder hint. Picking a base loads
        the *mesh only* of that base (no fields).
        """
        if not state.dataset_id:
            return
        # Expand the user's high-level pick (a base name and/or the
        # ``Globals`` switch) into the concrete PLAID feature paths
        # that :meth:`set_features` validates against the dataset
        # metadata. ``active_base`` is just a CGNS base name (e.g.
        # ``Base_2_2``), so we look up every constant / variable
        # feature path declared under that base before pushing it
        # downstream.
        # Picking a Base loads only the geometrical support of that
        # base (mesh coordinates, connectivities, GridLocation, ...
        # plus the eventual ``_times`` bookkeeping paths) - **no
        # field**. The user opts into individual fields afterwards
        # through the "Pre-select browsable field features" panel.
        # We therefore subtract every user-visible field path
        # (``available_features``) from the raw base expansion so the
        # initial Base toggle never streams scalar / vector data.
        features: list[str] = []
        # Restrict the user-visible "Pre-select browsable field
        # features" panel to the field paths that actually belong to
        # the currently-active base (plus the global field paths when
        # the Globals toggle is on). This keeps the checkbox panel
        # scoped to features the user can meaningfully load given
        # their current base selection, and the ``x / y`` counter
        # stays consistent with the listed checkboxes.
        all_field_paths = list(all_available_features.get("paths", []))
        all_field_set = set(all_field_paths)
        # When dropping a user-visible field path ``F`` from the base
        # expansion we must also drop its time-series companion
        # ``F_times`` if any: PLAID's ``_split_dict_feat`` would
        # otherwise classify ``F_times`` as a regular value (because
        # its trimmed counterpart ``F`` is no longer in the selected
        # set), which makes ``flat_dict_to_sample_dict`` trip on
        # ``Unexpected keys in row_val``.
        forbidden = all_field_set | {f"{p}_times" for p in all_field_set}
        globals_path_list = list(available_globals_paths.get("paths", []))
        globals_set = set(globals_path_list)
        # Field paths declared under the active base, computed by a
        # straight ``startswith`` test on the user-visible field list.
        # We deliberately do *not* go through ``list_base_paths`` here:
        # it returns the full base expansion (mesh coordinates,
        # connectivities, ...) which would not intersect with the
        # field-only ``all_field_paths`` if the dataset uses CGNS path
        # conventions that differ from the metadata catalogue (e.g.
        # casing, trailing components, ...). Filtering by prefix keeps
        # the visible list reliable across all dataset layouts.
        visible_fields: list[str] = []
        if state.active_base:
            base_prefix = f"{state.active_base}/"
            visible_fields.extend(
                p
                for p in all_field_paths
                if p.startswith(base_prefix) and p not in globals_set
            )
            try:
                with _silence_stderr():
                    base_paths = dataset_service.list_base_paths(
                        state.dataset_id, state.active_base
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to expand base %s: %s", state.active_base, exc)
                base_paths = []
            features.extend(p for p in base_paths if p not in forbidden)
        if state.show_globals:
            features.extend(globals_path_list)
            visible_fields.extend(p for p in globals_path_list if p in all_field_set)
        # Push the restricted list to the UI. ``available_features``
        # is sorted to keep checkbox order deterministic across
        # toggle flips on the same dataset. ``has_features`` stays
        # driven by the full superset (``all_field_paths``) so the
        # panel itself is always visible when the dataset declares any
        # field path: it is just the *content* of the panel that gets
        # filtered down to the active base / globals scope.
        state.available_features = sorted(visible_fields)
        state.has_features = bool(all_field_paths)
        # Preserve the user's previous field selection across toggle
        # flips: when they tick fields, then flip Globals on or off,
        # the field checkboxes must stay ticked. We keep every
        # previously-selected path that is still in the (possibly
        # narrowed) ``visible_fields`` set, and we re-inject those
        # selections plus their ``_times`` companions into the feature
        # list pushed to the service.
        previous_selection = list(state.selected_features or [])
        visible_set = set(state.available_features or [])
        kept_selection = [p for p in previous_selection if p in visible_set]
        state.selected_features = kept_selection
        # Re-inject the user-selected fields (and their ``_times``
        # companions if any) so the load actually carries the field
        # data, not just the base support / globals computed above.
        for path in kept_selection:
            features.append(path)
            times_companion = f"{path}_times"
            if times_companion in (
                set(all_field_paths) | {f"{q}_times" for q in all_field_paths}
            ):
                features.append(times_companion)
        # De-duplicate while preserving order.
        seen: set[str] = set()
        features = [p for p in features if not (p in seen or seen.add(p))]
        try:
            with _silence_stderr():
                dataset_service.set_features(state.dataset_id, features)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to set features: {exc}"
            return
        force_artifact_refresh["pending"] = True
        _refresh_samples()

    @state.change("active_base", "show_globals")
    def _on_user_filter(**_: object) -> None:
        if suppress_user_filter["pending"]:
            return
        _apply_user_filter()

    @state.change("field", "cmap", "show_edges", "iso_contour")
    def _on_view_params(**_: object) -> None:
        _apply_pipeline()

    @state.change("color_min", "color_max", "color_min_mode", "color_max_mode")
    def _on_color_range(**_: object) -> None:
        """Apply edited or automatically updated scalar color limits."""
        if (
            state.color_min,
            state.color_max,
            state.color_min_mode,
            state.color_max_mode,
        ) != last_displayed_color_range["values"]:
            _apply_pipeline()

    # --- Datasets root management ----------------------------------------

    @ctrl.set("open_in_paraview")
    def _open_in_paraview() -> None:
        """Serve the selected local dataset and open the ParaView plugin."""
        if not config.allow_root_change:
            return
        dataset_id = state.dataset_id
        if not dataset_id or dataset_id not in (state.local_dataset_ids or []):
            state.paraview_status = "Select a local dataset first."
            return
        try:
            # Re-discover rather than trusting a browser-supplied dataset id
            # as a filesystem path (or the editable datasets-root text field).
            dataset_service.check_dataset_access(dataset_id)
            dataset = next(
                entry
                for entry in dataset_service.list_datasets()
                if entry.dataset_id == dataset_id and not entry.is_streaming
            )
            from plaid.viewer.paraview_session import (  # noqa: PLC0415
                open_dataset_in_paraview,
            )

            session = open_dataset_in_paraview(Path(dataset.path))
        except StopIteration:
            state.paraview_status = "Selected local dataset is no longer available."
        except FileNotFoundError as exc:
            logger.exception("Failed to open dataset in ParaView")
            if exc.filename == os.environ.get("PARAVIEW_EXEC", "paraview"):
                state.paraview_status = (
                    "Cannot launch ParaView. Add paraview to your PATH, or set "
                    "PARAVIEW_EXEC to its executable path before starting "
                    "plaid-viewer."
                )
            else:
                state.paraview_status = f"Cannot open ParaView: {exc}"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to open dataset in ParaView")
            state.paraview_status = f"Cannot open ParaView: {exc}"
        else:
            state.paraview_status = (
                f"Opened {dataset_id} in ParaView (data API port {session.port})."
            )

    def _reload_dataset_list(*, root_changed: bool = False) -> None:
        """Re-discover datasets under the (possibly new) datasets root.

        Args:
            root_changed: Also refresh the view when the new selection has the
                same name as the previous one.
        """
        try:
            with _silence_stderr():
                new_datasets = dataset_service.list_datasets()
        except Exception as exc:  # noqa: BLE001
            state.status = f"Failed to list datasets: {exc}"
            new_datasets = []
        hub_set = set(dataset_service.hub_repos)
        local_ids = [d.dataset_id for d in new_datasets if d.dataset_id not in hub_set]
        hub_ids = [d.dataset_id for d in new_datasets if d.dataset_id in hub_set]
        new_ids = local_ids + hub_ids
        state.local_dataset_ids = local_ids
        state.hub_dataset_ids = hub_ids
        state.dataset_ids = new_ids
        # Force ``dataset_id`` to change so ``@state.change('dataset_id')``
        # fires and cascades through splits / samples / view refresh.
        # Pick from the list that matches the active source tab.
        if config.allow_dataset_change:
            active_ids = hub_ids if state.source_tab == "hub" else local_ids
            state.dataset_id = active_ids[0] if active_ids else None
        else:
            if dataset_service.pinned_dataset_id not in new_ids:
                dataset_service.pin_dataset(
                    _select_initial_dataset_id(
                        config.initial_dataset_id, local_ids, hub_ids
                    )
                    or ""
                )
            state.dataset_id = dataset_service.pinned_dataset_id or None
        if root_changed and not state.is_dirty("dataset_id"):
            # The ``dataset_id`` listener does not run for an unchanged name.
            _on_dataset()

        if not new_ids:
            state.splits = []
            state.split = None
            state.sample_ids = []
            state.sample_id = None
            state.sample_count = 0
            state.sample_max_index = 0
            state.base_options = []
            state.active_base = None
            state.field_options = []
            state.field = None
            state.sample_globals = []
            state.status = "No dataset found under the configured root."

    @ctrl.set("apply_datasets_root")
    def _apply_datasets_root() -> None:
        """Change the datasets root from the text field."""
        if not config.allow_root_change:
            return
        raw = (state.datasets_root_text or "").strip()
        if not raw:
            try:
                dataset_service.set_datasets_root(None)
            except Exception as exc:  # noqa: BLE001
                state.status = f"Failed to clear datasets root: {exc}"
                return
            _reload_dataset_list(root_changed=True)
            state.status = "Datasets root cleared."
            return
        try:
            resolved = dataset_service.set_datasets_root(raw)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Invalid datasets root: {exc}"
            return
        state.datasets_root_text = str(resolved) if resolved else ""
        _reload_dataset_list(root_changed=True)
        state.status = f"Datasets root set to {resolved}"

    def _load_browse_view(path: str | None) -> None:
        if not config.allow_root_change:
            return
        try:
            listing = dataset_service.list_subdirs(path)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Cannot browse: {exc}"
            return
        state.browse_cwd = listing["path"]
        state.browse_parent = listing["parent"]
        state.browse_entries = listing["entries"]

    @ctrl.set("open_browse_dialog")
    def _open_browse_dialog() -> None:
        if not config.allow_root_change:
            return
        start = (state.datasets_root_text or "").strip() or None
        try:
            _load_browse_view(start)
        except Exception:  # noqa: BLE001
            _load_browse_view(None)
        state.browse_dialog = True

    @ctrl.set("browse_cd")
    def _browse_cd(path: str) -> None:
        _load_browse_view(path)

    @ctrl.set("browse_up")
    def _browse_up() -> None:
        if state.browse_parent:
            _load_browse_view(state.browse_parent)

    @ctrl.set("browse_select")
    def _browse_select() -> None:
        """Use ``browse_cwd`` as the new datasets root."""
        state.datasets_root_text = state.browse_cwd
        state.browse_dialog = False
        _apply_datasets_root()

    @ctrl.set("add_hub_repo")
    def _add_hub_repo() -> None:
        """Register the repo id from the text field for streaming.

        Calls :meth:`PlaidDatasetService.add_hub_dataset`, then rebuilds
        the dataset list so the new entry is immediately selectable from
        the dropdown.
        """
        if not config.allow_root_change:
            return
        raw = (state.hub_repo_input or "").strip()
        if not raw:
            state.status = "Enter a Hugging Face repo id (e.g. namespace/name)."
            return
        try:
            normalised = dataset_service.add_hub_dataset(raw)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Invalid repo id: {exc}"
            return
        state.hub_repos = list(dataset_service.hub_repos)
        state.hub_repo_input = ""
        _reload_dataset_list()
        # Select the newly added hub dataset to give immediate feedback when
        # dataset selection is user-controlled. Pinned deployments keep their
        # configured dataset.
        if config.allow_dataset_change and normalised in (state.dataset_ids or []):
            state.dataset_id = normalised
        state.status = f"Streaming from {normalised}"

    @ctrl.set("remove_hub_repo")
    def _remove_hub_repo(repo_id: str) -> None:
        """Unregister a previously added hub repo."""
        if not config.allow_root_change:
            return
        dataset_service.remove_hub_dataset(repo_id)
        state.hub_repos = list(dataset_service.hub_repos)
        _reload_dataset_list()
        state.status = f"Removed hub dataset {repo_id}"

    @ctrl.set("stream_next")
    def _stream_next() -> None:
        """Advance the streaming cursor and load the next sample.

        Handler behind the "Next" button shown (instead of the sample
        slider) when the active dataset is a Hugging Face Hub stream.
        The cursor is advanced one step on the service-side
        ``_StreamCursor``; ``sample_id`` is then set to the new 0-based
        step number so the existing ``@state.change("sample_id")``
        plumbing fires and pushes the fresh sample through the VTK
        pipeline.
        """
        if not state.is_streaming or state.dataset_id is None:
            return
        if state.stream_exhausted:
            return
        split = state.split if state.split != "__default__" else None
        try:
            dataset_service.advance_stream_cursor(state.dataset_id, split)
        except StopIteration:
            state.stream_exhausted = True
            state.status = "Stream exhausted."
            return
        # Advance the UI counters. ``sample_id`` stays at the
        # ``STREAM_CURSOR_ID`` sentinel ("cursor") because
        # :meth:`PlaidDatasetService.load_sample` needs that sentinel to
        # route through ``converter.sample_to_plaid`` (IterableDatasets
        # have no ``to_plaid(dataset, index)`` random-access path).
        # Instead of mutating ``sample_id`` we refresh the view
        # directly; the service-side cursor has already moved one step
        # forward so ``load_sample`` will pick up the new record.
        new_position = int(state.stream_position) + 1
        state.stream_position = new_position
        state.sample_count = new_position + 1
        state.sample_max_index = new_position
        state.sample_index = new_position
        state.sample_id = STREAM_CURSOR_ID
        # ``sample_id`` did not actually change (both times the sentinel
        # ``STREAM_CURSOR_ID``), so the ``@state.change("sample_id")``
        # listener is skipped. Refresh the view directly instead. The
        # status bar text is set inside ``_refresh_sample_view_impl`` as
        # a 0-based step label for streaming mode.
        _refresh_sample_view()

    @ctrl.set("reset_camera")
    def _reset_camera() -> None:

        # With VtkRemoteView the camera lives on the server, so resetting
        # it server-side in ``pipeline.reset_camera`` and pushing a new
        # frame via ``ctrl.view_update`` is enough: the browser only
        # renders the images we send it.
        _apply_pipeline(reset_camera=True)

    # --- UI ---------------------------------------------------------------

    explorer.explore_figure = build_layout(server, pipeline)

    # Trigger initial population.
    _refresh_available_features()
    _refresh_splits()

    return server
