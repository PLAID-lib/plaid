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

import logging
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    pass

from plaid.cli.serve import _is_allowed_request
from plaid.viewer.config import ViewerConfig
from plaid.viewer.models import SampleRef
from plaid.viewer.services import ParaviewArtifactService, PlaidDatasetService
from plaid.viewer.trame_app.dataset_sources import (
    _select_initial_dataset_id,
    register_dataset_sources,
)
from plaid.viewer.trame_app.features import register_features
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
from plaid.viewer.trame_app.navigation import register_navigation
from plaid.viewer.trame_app.time_axis import register_time_axis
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
    _scalar_bar_label_format,
    _show_scalar_bar_for_field,
    _silence_stderr,
    _update_view,
    _VtkPipeline,
)

logger = logging.getLogger(__name__)

_RANGE_MODES = ["Dynamic", "Fix", "Grow only"]


# ---------------------------------------------------------------------------
# Trame server
# ---------------------------------------------------------------------------


def _host_middleware(config: ViewerConfig) -> Any:
    """Build the check of the host and origin, for every route and the WebSocket.

    Args:
        config: Viewer configuration, with the accepted hosts.

    Returns:
        The aiohttp middleware.
    """
    from aiohttp import web

    declared = {name.lower() for name in config.allowed_hosts}
    allowed_hosts = {"localhost", config.host.lower(), *declared}

    @web.middleware
    async def _check_host(request: Any, handler: Any) -> Any:
        # A proxy can replace the host: pages of the declared names are accepted too.
        if _is_allowed_request(
            request.headers.getall("Host", []),
            request.headers.get("Origin"),
            allowed_hosts,
            declared,
        ):
            return await handler(request)
        return web.Response(
            status=403,
            text="Host is not allowed; use an IP address, localhost, or a name "
            "declared with --allowed-host. Pages of other sites cannot send requests",
        )

    return _check_host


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
    from trame.app import get_server

    _install_vtk_log_router()

    # The state of trame has no declared attributes.
    server = cast(Any, get_server(client_type="vue3"))
    state, ctrl = server.state, server.controller
    config = dataset_service._config

    @ctrl.add("on_server_bind")
    def _bind_host_middleware(wslink_server: Any) -> None:
        # First, so that a refused request reaches no other middleware.
        wslink_server.app.middlewares.insert(0, _host_middleware(config))

    pipeline = _VtkPipeline()
    # One-shot flag raised by ``_apply_features`` so the next
    # ``_refresh_sample_view_impl`` call rebuilds the ParaView artifact
    # from scratch (its on-disk cache key does not include the feature
    # filter, so without this force-refresh the renderer would keep
    # showing the pre-filter CGNS file).
    force_artifact_refresh: dict[str, bool] = {"pending": False}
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

    def _refresh_field_options(*, keep_field: bool = False) -> None:
        """Restrict the field dropdown to arrays present in the active base.

        ``_list_point_and_cell_fields`` walks the reader's current output,
        which reflects the currently enabled base selection, so fields
        belonging to unselected bases are hidden.

        Args:
            keep_field: Keep the selected field even if it is absent, because
                another time of the sample has it.
        """
        if pipeline.reader is None:
            state.field_options = []
            state.field = None
            return
        points, cells = _list_point_and_cell_fields(pipeline.reader.GetOutput())
        options = [f"point:{n}" for n in points] + [f"cell:{n}" for n in cells]
        state.field_options = options
        # Preserve the previously selected field if it is still available.
        if state.field not in options and not (keep_field and state.field):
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
            with _silence_stderr():
                dataset_service.discover_sample_features(ref)
        except Exception as exc:  # noqa: BLE001 - the sample can still be shown
            logger.warning("Failed to list the features of the sample: %s", exc)
        try:
            current_features = dataset_service.get_features(state.dataset_id)
        except Exception:  # noqa: BLE001
            current_features = None
        if current_features is not None and len(current_features) == 0:
            # The last loaded sample may have fewer bases than the dataset.
            try:
                with _silence_stderr():
                    state.base_options = dataset_service.list_available_bases(
                        state.dataset_id
                    )
            except Exception as exc:  # noqa: BLE001 - keep the previous bases
                logger.warning("Failed to list bases: %s", exc)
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
            # Dropping a base that the new sample lacks fires
            # ``_on_user_filter``, which empties the filter to match.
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
            state.active_base = new_active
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
            # Samples and times of a base share the camera, bases do not.
            base = (dataset_service.datasets_root, state.dataset_id, state.active_base)
            _apply_pipeline(reset_camera=pipeline.camera_base != base)
            pipeline.camera_base = base
        except Exception as exc:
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
            computed_range = _compute_field_range(
                pipeline.reader.GetOutput(), name, association
            )
            field_range = (
                computed_range
                or (
                    color_range_history["field"] == state.field
                    and color_range_history["range"]
                )
                or (0.0, 1.0)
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
                # The limits of a constant field are equal: only refuse typed ones.
                typed = "Fix" in (state.color_min_mode, state.color_max_mode)
                if typed and lo >= hi:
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
                if computed_range is None:
                    state.color_range_error = (
                        f"No valid value of {name} in this sample and time "
                        "(missing or NaN)"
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

    refresh_splits, refresh_samples = register_navigation(
        server, dataset_service, _empty_vtk_scene, _clear_scene, _refresh_sample_view
    )

    def _redraw_time_step() -> None:
        """Redraw the mesh and list the fields of the new time."""
        _refresh_field_options(keep_field=True)
        _apply_pipeline()

    register_time_axis(
        server, dataset_service, pipeline, globals_snapshot, _redraw_time_step
    )
    refresh_available_features = register_features(
        server,
        dataset_service,
        force_artifact_refresh,
        refresh_samples,
    )
    explorer, discard_globals = register_globals_explorer(
        server, dataset_service, artifact_service._cache_root
    )
    register_dataset_sources(
        server,
        dataset_service,
        refresh_available_features,
        refresh_splits,
        discard_globals,
    )

    @state.change("viewer_tab")
    def _on_viewer_tab(**_: object) -> None:
        """Push a fresh VTK frame when the sample panel becomes visible."""
        if state.viewer_tab == "sample":
            _update_view(server, ctrl)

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
    refresh_available_features()
    refresh_splits()

    return server
