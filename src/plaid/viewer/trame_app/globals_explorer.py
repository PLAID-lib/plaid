"""Handlers of the "Dataset Globals" panel: extraction, plots, reports and CSV."""

from __future__ import annotations

import asyncio
import logging
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plaid.viewer.services import PlaidDatasetService
from plaid.viewer.trame_app.globals_helpers import (
    _filter_global_names,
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

logger = logging.getLogger(__name__)


@dataclass
class _GlobalsExplorer:
    """Values that the handlers of the Globals panel replace over time."""

    # Column-wise Globals of the last extraction (``PreparedGlobals``).
    prepared_globals: Any = None
    # Time step ("first" or "last") the current ``prepared_globals`` came from.
    extracted_time_step: str = ""
    report_path: Path | None = None
    explore_plot_figure: object | None = None
    # Plotly widget of the page, set once the layout is built.
    explore_figure: Any = None


def register_globals_explorer(  # pragma: no cover - trame/VTK UI startup is not CI-headless safe
    server: Any, dataset_service: PlaidDatasetService, report_root: Path
) -> tuple[_GlobalsExplorer, Callable[[], None]]:
    """Register the routes and handlers of the Globals panel on ``server``.

    Args:
        server: Trame server, before it starts.
        dataset_service: Extracts the Globals of the selected dataset.
        report_root: Ephemeral directory that receives the skrub reports.

    Returns:
        The panel's values, and the function that drops the extracted Globals.
    """
    from trame.app import asynchronous

    state, ctrl = server.state, server.controller
    explorer = _GlobalsExplorer()

    # Register a report-only static route before the trame server starts.
    # The cache root is ephemeral and its contents disappear on shutdown.
    report_dir = report_root / "skrub_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_route = f"/plaid-skrub-{secrets.token_urlsafe(24)}"
    server.serve[report_route] = str(report_dir)
    report_generation = {"value": 0}
    # CSV exports are streamed on request instead of being encoded as data
    # URLs in the shared state (wide Globals produce gigabytes of CSV).
    csv_route = f"/plaid-globals-csv-{secrets.token_urlsafe(24)}"
    csv_exports: dict[str, Any] = {}

    @ctrl.add("on_server_bind")
    def _bind_csv_route(wslink_server: Any) -> None:
        from aiohttp import web

        async def _csv(request: Any) -> Any:
            export = csv_exports.get(request.match_info["name"])
            if export is None:
                raise web.HTTPNotFound()
            chunks, filename = export()
            return await _stream_csv(request, chunks, filename)

        wslink_server.app.router.add_get(f"{csv_route}/{{name}}", _csv)

    explore_constraints: dict[int, object] = {}
    explore_selected_points: set[tuple[str, str]] = set()

    def _discard_globals() -> None:
        """Drop the extracted Globals and everything derived from them."""
        _reset_globals_outputs()
        state.explore_compare_splits = False
        explorer.prepared_globals = None
        state.explore_splits = []
        state.explore_names = []
        state.explore_selected_globals = []
        state.explore_filtered_names = []
        state.explore_label_names = []
        state.explore_filtered_label_names = []
        state.explore_has_plot = False
        state.explore_status = "Click Extract Globals to load all splits."

    @state.change("explore_time_step")
    def _on_time_step(**_: object) -> None:
        # Extraction is slow, so it is never re-run automatically: the stale
        # Globals are dropped until the user clicks Extract Globals again.
        _discard_globals()

    def _clear_globals_report() -> None:
        """Remove the previous report and invalidate its browser link."""
        # Reports still being written for an older selection are discarded.
        report_generation["value"] += 1
        state.explore_report_url = ""
        state.explore_report_error = ""
        if explorer.report_path is not None:
            explorer.report_path.unlink(missing_ok=True)
            explorer.report_path = None

    @state.change("explore_compare_splits")
    def _on_compare_splits(**_: object) -> None:
        """Invalidate a report when its global/per-split mode changes."""
        _clear_globals_report()

    def _publish_csv(
        name: str,
        selected: set[tuple[str, str]] | None,
        columns: list[str] | None = None,
    ) -> str:
        """Register a streamed CSV export of the current Globals.

        Args:
            name: Export slot, replaced by later exports with the same name.
            selected: Optional ``(split, sample_id)`` rows to export.
            columns: Optional Global columns, defaulting to all of them.

        Returns:
            Relative download URL, unique per extraction and selection.
        """
        from plaid.viewer.global_plots import iter_globals_csv

        prepared = explorer.prepared_globals
        rows = None if selected is None else set(selected)
        filename = f"plaid_globals_{name}.csv"
        token = f"{name}-{secrets.token_urlsafe(12)}"
        for key in [key for key in csv_exports if key.startswith(f"{name}-")]:
            del csv_exports[key]
        csv_exports[token] = lambda: (
            iter_globals_csv(prepared, rows, columns=columns),
            filename,
        )
        return f"{csv_route.lstrip('/')}/{token}"

    def _selected_columns() -> list[str]:
        """Return the table columns of the checked Globals, text ones first."""
        if explorer.prepared_globals is None:
            return []
        return _report_columns(
            list(state.explore_selected_globals or []),
            explorer.prepared_globals.text_names,
        )

    def _refresh_selected_globals() -> None:
        """Propagate the shared Global selection to axes and exports."""
        names = list(state.explore_names or [])
        selected = list(state.explore_selected_globals or [])
        # Scatter axes are chosen among the checked Globals (all when none is
        # checked, as computed in the X/Y/Z selects); keep them valid and distinct.
        axis_names = selected or names
        used: list[str | None] = []
        for key in ("explore_x", "explore_y", "explore_z"):
            if state[key] not in axis_names or state[key] in used:
                state[key] = next((n for n in axis_names if n not in used), None)
            used.append(state[key])
        state.explore_columns_csv_url = (
            _publish_csv("columns", None, _selected_columns()) if selected else ""
        )
        state.explore_report_blocker = _report_blocker(
            selected,
            explorer.prepared_globals.text_names if explorer.prepared_globals else [],
        )
        # A report always reflects the selection it was generated from.
        _clear_globals_report()

    def _reset_globals_outputs() -> None:
        """Invalidate the plot, selections and exports of the last extraction."""
        _clear_globals_report()
        csv_exports.clear()
        explorer.explore_plot_figure = None
        explore_constraints.clear()
        explore_selected_points.clear()
        state.explore_plot_requested = False
        state.explore_has_plot = False
        state.explore_plot_message = ""
        state.explore_csv_url = ""
        state.explore_columns_csv_url = ""
        state.explore_report_blocker = ""
        state.explore_selected_csv_url = ""
        state.explore_has_selection = False
        state.explore_selected_count = 0
        state.explore_selected_yaml = ""

    def _set_explore_status(message: str) -> None:
        """Update the status line from the extraction task."""
        # The message of a fast extraction can arrive after its end (Python 3.14).
        if state.explore_extracting:
            with state:
                state.explore_status = message

    async def _extract_globals_task(dataset_id: str, time_step: str) -> None:
        """Read and prepare Globals off the event loop, then publish them.

        Wide datasets take tens of seconds to read; running in a worker
        thread keeps the interface responsive and lets it display progress.
        """
        from plaid.viewer.global_plots import prepare_globals

        root = dataset_service.datasets_root
        loop = asyncio.get_running_loop()
        last_report = {"time": 0.0}

        def _progress(split: str, done: int, total: int) -> None:
            now = loop.time()
            if done < total and now - last_report["time"] < 0.5:
                return
            last_report["time"] = now
            loop.call_soon_threadsafe(
                _set_explore_status,
                f"Extracting Globals from split {split}: {done}/{total} samples...",
            )

        def _work() -> tuple[dict, Any]:
            data = dataset_service.extract_globals(
                dataset_id, time_step=time_step, progress=_progress
            )
            loop.call_soon_threadsafe(_set_explore_status, "Preparing Globals...")
            return data, prepare_globals(data)

        try:
            data, prepared = await asyncio.to_thread(_work)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to extract Globals: %s", exc)
            with state:
                state.explore_status = f"Failed to extract Globals: {exc}"
                state.explore_extracting = False
            return
        with state:
            state.explore_extracting = False
            if (
                state.dataset_id != dataset_id
                or state.explore_time_step != time_step
                or dataset_service.datasets_root != root
            ):
                # The user switched datasets, root or time step meanwhile.
                state.explore_status = "Click Extract Globals to load all splits."
                return
            explorer.prepared_globals = prepared
            explorer.extracted_time_step = time_step
            names = prepared.names
            state.explore_names = names
            # Nothing is selected after an extraction, whatever its size: the
            # user picks Globals with the filter ("Check" on an empty filter
            # selects them all).
            state.explore_selected_globals = []
            _refresh_explore_global_filter()
            state.explore_label_names = ["sample_id", *prepared.label_names]
            state.explore_filtered_label_names = _label_options(
                state.explore_label_names, names, []
            )
            state.explore_splits = list(prepared.splits)
            state.explore_x = state.explore_y = state.explore_z = None
            _refresh_selected_globals()
            state.explore_csv_url = _publish_csv("all", None)
            count = sum(len(prepared.sample_ids(split)) for split in prepared.splits)
            state.explore_status = (
                f"Extracted {count} samples from {len(prepared.splits)} splits. "
                f"{len(names)} numeric scalar Globals. Select Globals, choose "
                "axes and click Draw plot. Missing or non-scalar values leave "
                "gaps in parallel plots."
            )

    @ctrl.set("extract_globals")
    def _extract_globals() -> None:
        """Collect Global values independently from the active mesh filter."""
        if state.explore_extracting:
            return
        _reset_globals_outputs()
        if not state.dataset_id or state.is_streaming:
            state.explore_status = (
                "Globals exploration is unavailable for streaming datasets."
            )
            return
        explorer.prepared_globals = None
        state.explore_extracting = True
        state.explore_status = "Extracting Globals from all splits..."
        asynchronous.create_task(
            _extract_globals_task(state.dataset_id, state.explore_time_step)
        )

    async def _globals_report_task(
        dataset_id: str, title: str, per_split: bool
    ) -> None:
        """Write the skrub report in a worker thread and publish its link."""
        from plaid.viewer.global_plots import globals_dataframe

        prepared = explorer.prepared_globals
        if prepared is None:  # pragma: no cover - guarded by the button
            return
        generation = report_generation["value"]
        columns = _report_columns(
            list(state.explore_selected_globals or []), prepared.text_names
        )
        path = report_dir / f"{secrets.token_urlsafe(24)}.html"

        write = _write_split_reports if per_split else _write_globals_report

        def _work() -> None:
            write(globals_dataframe(prepared, columns=columns), path, title)

        try:
            await asyncio.to_thread(_work)
        except Exception as exc:  # noqa: BLE001
            path.unlink(missing_ok=True)
            logger.warning("Failed to generate skrub report: %s", exc)
            with state:
                state.explore_report_running = False
                state.explore_report_error = f"Skrub report unavailable: {exc}"
            return
        with state:
            state.explore_report_running = False
            if (
                report_generation["value"] != generation
                or explorer.prepared_globals is not prepared
                or state.dataset_id != dataset_id
            ):
                # Superseded by a new extraction or Global selection.
                path.unlink(missing_ok=True)
                return
            explorer.report_path = path
            state.explore_report_url = f"{report_route.lstrip('/')}/{path.name}"

    def _start_globals_report(per_split: bool) -> None:
        """Build the skrub report of the selected Globals on request."""
        if (
            explorer.prepared_globals is None
            or state.explore_report_running
            or not state.explore_selected_globals
            or state.explore_report_blocker
        ):
            return
        _clear_globals_report()
        state.explore_report_running = True
        title = f"{state.dataset_id} — {explorer.extracted_time_step} timestep"
        if per_split:
            title += " by split"
        asynchronous.create_task(
            _globals_report_task(state.dataset_id, title, per_split)
        )

    @ctrl.set("generate_globals_report")
    def _generate_globals_report() -> None:
        """Build a global or per-split report according to the viewer switch."""
        _start_globals_report(
            per_split=bool(state.explore_compare_splits) and len(state.splits or []) > 1
        )

    def _refresh_selected_csv() -> None:
        """Publish selected scatter points or brushed parcoords rows as CSV."""
        state.explore_selected_csv_url = ""
        state.explore_has_selection = False
        state.explore_selected_count = 0
        state.explore_selected_yaml = ""
        if explorer.prepared_globals is None:
            return
        if state.explore_plot in ("1D", "2D"):
            selected = explore_selected_points
        elif (
            state.explore_plot == "parallel"
            and state.explore_parallel_mode == "parcoords"
            and explore_constraints
        ):
            selected = _parcoords_selected_rows(
                explorer.explore_plot_figure, explore_constraints
            )
        else:
            return
        if selected:
            state.explore_selected_count = len(selected)
            state.explore_selected_yaml = _selected_rows_yaml(
                explorer.prepared_globals, selected
            )
            state.explore_selected_csv_url = _publish_csv("samples", selected)
            state.explore_has_selection = True

    @ctrl.set("scatter_selected")
    def _scatter_selected(points: object) -> None:
        """Save the samples selected with a 1D/2D Plotly box or lasso."""
        if state.explore_plot not in ("1D", "2D"):
            return
        explore_selected_points.clear()
        explore_selected_points.update(
            _scatter_selected_rows(explorer.explore_plot_figure, points)
        )
        _refresh_selected_csv()

    @ctrl.set("scatter_click")
    def _scatter_click(points: object) -> None:
        """Toggle a clicked 1D/2D point in the CSV selection."""
        if state.explore_plot not in ("1D", "2D"):
            return
        for row in _scatter_selected_rows(explorer.explore_plot_figure, points):
            if row in explore_selected_points:
                explore_selected_points.remove(row)
            else:
                explore_selected_points.add(row)
        _refresh_selected_csv()

    @ctrl.set("scatter_deselect")
    def _scatter_deselect() -> None:
        """Clear the CSV selection when Plotly deselects scatter points."""
        if state.explore_plot in ("1D", "2D"):
            explore_selected_points.clear()
            _refresh_selected_csv()

    @ctrl.set("parcoords_restyle")
    def _parcoords_restyle(event: object) -> None:
        """Track Plotly axis brushes without treating unbrushed lines as selected."""
        if (
            state.explore_plot != "parallel"
            or state.explore_parallel_mode != "parcoords"
        ):
            return
        if not isinstance(event, (list, tuple)) or not event:
            return
        changes = event[0]
        if not isinstance(changes, dict):
            return
        for key, value in changes.items():
            if not isinstance(key, str):
                continue
            match = re.fullmatch(r"dimensions\[(\d+)\]\.constraintrange", key)
            if match:
                axis = int(match.group(1))
                if value is None or value == []:
                    explore_constraints.pop(axis, None)
                else:
                    explore_constraints[axis] = value
        _refresh_selected_csv()

    def _refresh_explore_global_filter() -> None:
        """Update the visible checklist from the current regex and names."""
        matches, error = _filter_global_names(
            list(state.explore_names or []), state.explore_global_filter or ""
        )
        state.explore_filtered_names = matches
        state.explore_global_filter_error = error

    @state.change("explore_selected_globals")
    def _on_selected_globals(**_: object) -> None:
        """Update axes, CSV columns and the report when Globals are checked."""
        state.explore_filtered_label_names = _label_options(
            list(state.explore_label_names or []),
            list(state.explore_names or []),
            list(state.explore_selected_globals or []),
        )
        if explorer.prepared_globals is not None:
            _refresh_selected_globals()

    @state.change("explore_global_filter")
    def _on_explore_global_filter(**_: object) -> None:
        """Refresh the checklist as the user types a regular expression."""
        _refresh_explore_global_filter()

    @ctrl.set("check_filtered_globals")
    def _check_filtered_globals() -> None:
        """Check only Globals currently visible in the filtered checklist."""
        _refresh_explore_global_filter()
        state.explore_selected_globals = _select_filtered_globals(
            list(state.explore_names or []),
            list(state.explore_selected_globals or []),
            list(state.explore_filtered_names or []),
            True,
        )

    @ctrl.set("uncheck_filtered_globals")
    def _uncheck_filtered_globals() -> None:
        """Uncheck only Globals currently visible in the filtered checklist."""
        _refresh_explore_global_filter()
        state.explore_selected_globals = _select_filtered_globals(
            list(state.explore_names or []),
            list(state.explore_selected_globals or []),
            list(state.explore_filtered_names or []),
            False,
        )

    def _render_explore_plot() -> None:
        """Update the plot from the selected splits and Global axes."""
        explore_constraints.clear()
        explore_selected_points.clear()
        explorer.explore_plot_figure = None
        state.explore_selected_csv_url = ""
        state.explore_has_selection = False
        state.explore_selected_count = 0
        state.explore_selected_yaml = ""
        state.explore_plot_message = ""
        if explorer.prepared_globals is None:
            state.explore_has_plot = False
            return
        from plaid.viewer.global_plots import build_globals_figure

        splits = list(state.explore_splits or [])
        blocker = _plot_blocker(
            state.explore_plot,
            state.explore_parallel_mode,
            list(state.explore_selected_globals or []),
            sum(len(explorer.prepared_globals.sample_ids(split)) for split in splits),
        )
        if blocker:
            state.explore_has_plot = False
            state.explore_plot_message = blocker
            return
        axes = [state.explore_x, state.explore_y, state.explore_z]
        try:
            figure = build_globals_figure(
                explorer.prepared_globals,
                splits,
                state.explore_plot,
                axes,
                state.explore_label if state.explore_labels else None,
                parallel_fields=list(state.explore_selected_globals or []),
                parallel_mode=state.explore_parallel_mode,
            )
            state.explore_has_plot = False
            if figure is not None:
                explorer.explore_plot_figure = figure
                explorer.explore_figure.update(figure)
                state.explore_has_plot = True
            else:
                state.explore_plot_message = (
                    "Nothing to plot: check the splits and axes."
                )
        except Exception as exc:  # noqa: BLE001
            state.explore_has_plot = False
            state.explore_status = f"Failed to draw Globals: {exc}"

    @state.change(
        "explore_splits",
        "explore_selected_globals",
        "explore_parallel_mode",
        "explore_plot",
        "explore_x",
        "explore_y",
        "explore_z",
        "explore_labels",
        "explore_label",
    )
    def _on_explore_selection(**_: object) -> None:
        """Clear a drawn plot when the configuration changes.

        Redrawing on every change would render intermediate (possibly very
        heavy) configurations; the user redraws with "Draw plot" instead.
        """
        if not state.explore_plot_requested:
            return
        state.explore_plot_requested = False
        explorer.explore_plot_figure = None
        explore_constraints.clear()
        explore_selected_points.clear()
        state.explore_has_plot = False
        state.explore_plot_message = ""
        state.explore_selected_csv_url = ""
        state.explore_has_selection = False
        state.explore_selected_count = 0
        state.explore_selected_yaml = ""

    @ctrl.set("draw_globals_plot")
    def _draw_globals_plot() -> None:
        """Draw the plot for the current configuration."""
        _render_explore_plot()
        state.explore_plot_requested = bool(state.explore_has_plot)

    return explorer, _discard_globals
