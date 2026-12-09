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
import contextlib
import json
import logging
import math
import os
import re
import secrets
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

from plaid.viewer.models import SampleRef
from plaid.viewer.services import ParaviewArtifactService, PlaidDatasetService
from plaid.viewer.services.plaid_dataset_service import STREAM_CURSOR_ID

logger = logging.getLogger(__name__)

_COLORMAPS = ["viridis", "plasma", "inferno", "magma", "coolwarm", "turbo", "jet"]
_RANGE_MODES = ["Dynamic", "Fix", "Grow only"]
CONTINUOUS_COLORS = 256
ISO_CONTOUR_LEVELS = 9
_DEFAULT_SCALAR_BAR_LABELS = 5

_VTK_LOG_ROUTER_INSTALLED = False
_C_STDERR_REROUTED = False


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


def _filter_global_names(names: list[str], pattern: str) -> tuple[list[str], str]:
    """Filter Global names by regex without changing their selection.

    Args:
        names: All plottable Global names.
        pattern: Regular expression to search for in each name.

    Returns:
        Matching names and an error message (empty for a valid pattern).
    """
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return [], f"Invalid regular expression: {exc}"
    return [name for name in names if regex.search(name)], ""


def _label_options(
    label_names: list[str], names: list[str], selected: list[str]
) -> list[str]:
    """Limit plottable label Globals to the checked axes selection.

    Args:
        label_names: All available labels, including sample IDs and text Globals.
        names: Plottable numeric Global names.
        selected: Checked numeric Globals.

    Returns:
        Available labels in their original order, keeping label-only fields.
    """
    if not selected:
        return label_names
    plottable = set(names)
    checked = set(selected)
    return [name for name in label_names if name not in plottable or name in checked]


def _select_filtered_globals(
    names: list[str], selected: list[str], filtered: list[str], check: bool
) -> list[str]:
    """Check or uncheck only visible Globals, preserving other selections.

    Args:
        names: All plottable Global names, in display order.
        selected: Currently selected Global names.
        filtered: Names visible in the filtered checklist.
        check: Whether to check (rather than uncheck) visible names.

    Returns:
        Updated selection in display order.
    """
    selected_set = set(selected)
    filtered_set = set(filtered)
    if check:
        selected_set.update(filtered_set)
    else:
        selected_set.difference_update(filtered_set)
    return [name for name in names if name in selected_set]


# skrub needs ~3 ms and ~13 kB of HTML per column without plots, ~26 ms and
# ~29 kB with distribution plots, and associations grow faster than the
# number of columns. Wide vector Globals (tens of thousands of components)
# would take minutes and produce a report too large for a browser tab, so
# the report covers the selected Globals, with plots only for small sets,
# and is refused (never silently truncated) beyond SKRUB_MAX_COLUMNS.
SKRUB_MAX_COLUMNS = 2000
SKRUB_MAX_PLOT_COLUMNS = 500
SKRUB_MAX_ASSOCIATION_COLUMNS = 200
# The "lines" parallel renderer draws one SVG trace per sample; beyond a few
# hundred samples the browser freezes (7352 samples x 47 axes = 21 MB of
# figure JSON), while "parcoords" draws a single WebGL trace.
PARALLEL_LINES_MAX_SAMPLES = 500


def _plot_blocker(
    kind: str, parallel_mode: str, selected: list[str], samples: int
) -> str:
    """Explain why a plot configuration must not be drawn.

    Args:
        kind: Plot type (``1D``, ``2D``, ``3D`` or ``parallel``).
        parallel_mode: Parallel renderer, ``lines`` or ``parcoords``.
        selected: Selected Globals, used as parallel axes.
        samples: Number of samples in the selected splits.

    Returns:
        A user-facing message, or an empty string if the plot can be drawn.
    """
    if kind != "parallel":
        return ""
    if not selected:
        return "Select the Globals to use as parallel axes."
    if parallel_mode == "lines" and samples > PARALLEL_LINES_MAX_SAMPLES:
        return (
            f"The lines renderer draws one trace per sample and would freeze "
            f"the browser with {samples} samples (limit "
            f"{PARALLEL_LINES_MAX_SAMPLES}). Use parcoords or select fewer "
            "splits."
        )
    return ""


async def _stream_csv(request: Any, chunks: Any, filename: str) -> Any:
    """Stream CSV chunks as an HTTP download.

    The export is encoded block by block in a worker thread, so neither the
    complete CSV nor a base64 copy of it is held in memory or in trame state.

    Args:
        request: aiohttp request.
        chunks: Iterator of encoded CSV blocks.
        filename: Suggested download filename.

    Returns:
        The completed ``aiohttp.web.StreamResponse``.
    """
    from aiohttp import web  # noqa: PLC0415

    response = web.StreamResponse(
        headers={
            "Content-Type": "text/csv; charset=utf-8",
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        }
    )
    await response.prepare(request)
    iterator = iter(chunks)
    sentinel = object()
    while (chunk := await asyncio.to_thread(next, iterator, sentinel)) is not sentinel:
        await response.write(chunk)  # type: ignore[arg-type]
    await response.write_eof()
    return response


def _report_columns(selected: list[str], text_names: list[str]) -> list[str]:
    """Choose the table columns of the selected Globals.

    Args:
        selected: Checked numeric Globals, in display order.
        text_names: Text Globals (e.g. case names), always included first.

    Returns:
        Text Globals followed by the selected Globals.
    """
    return [*text_names, *(name for name in selected if name not in text_names)]


def _report_blocker(selected: list[str], text_names: list[str]) -> str:
    """Explain why the skrub report of a selection must not be generated.

    Args:
        selected: Checked numeric Globals.
        text_names: Text Globals added to every report.

    Returns:
        A user-facing message, or an empty string if the report can be built.
    """
    if not selected:
        return ""  # The button is disabled and the selection hint is shown.
    count = len(_report_columns(selected, text_names))
    if count > SKRUB_MAX_COLUMNS:
        return (
            f"{count} columns selected: the skrub report is limited to "
            f"{SKRUB_MAX_COLUMNS}. Refine the filter to select fewer Globals."
        )
    return ""


def _globals_table_report(dataframe: Any, title: str) -> Any:
    """Build the skrub report of extracted Globals.

    Distribution plots and column associations are only computed for small
    tables (see :data:`SKRUB_MAX_PLOT_COLUMNS`); skrub's own default would
    disable them beyond 30 columns.

    Args:
        dataframe: Table of extracted Globals with split and sample_id columns.
        title: Label displayed at the top of the report.

    Returns:
        A ``skrub.TableReport``.
    """
    import matplotlib  # noqa: PLC0415

    # skrub draws its plots with pyplot in a worker thread: GUI backends such
    # as TkAgg are not thread-safe and abort the process when their figures
    # are collected, so render off-screen.
    matplotlib.use("Agg")
    from skrub import TableReport  # noqa: PLC0415

    shown = dataframe.shape[1] - 2  # Excluding split and sample_id.
    return TableReport(
        dataframe,
        title=title,
        plot_distributions=shown <= SKRUB_MAX_PLOT_COLUMNS,
        compute_associations=shown <= SKRUB_MAX_ASSOCIATION_COLUMNS,
    )


def _write_globals_report(dataframe: Any, path: Path, title: str) -> None:
    """Write a standalone skrub analysis of the extracted Globals.

    Args:
        dataframe: Table of extracted Globals across all splits.
        path: Destination HTML file within the viewer's report directory.
        title: Dataset and time-step label for the report.

    Returns:
        None.
    """
    _globals_table_report(dataframe, title).write_html(path)


# Mirrors tab changes across the stacked reports. It relies on skrub's report
# markup (open shadow roots, tab buttons with data-role/data-target-panel-id,
# data-is-selected on the active tab), checked by tests/viewer.
_TAB_SYNC_SCRIPT = """
<script>
// Observers start after skrub's own deferred init has selected the first tab.
window.addEventListener("load", () => setTimeout(() => {
  const reports = [...document.querySelectorAll("skrub-table-report")].filter(
    (report) => report.shadowRoot
  );
  const tabSelector = "button[data-role='tab']";
  const tabs = (report) => [...report.shadowRoot.querySelectorAll(tabSelector)];
  const selected = (report) =>
    tabs(report).find((tab) => tab.hasAttribute("data-is-selected"));
  // Observer callbacks are asynchronous: tracking the shared panel stops the
  // tabs clicked below from re-triggering a sync from their own report.
  let current = reports.length ? selected(reports[0])?.dataset.targetPanelId : null;
  const sync = (source, tab) => {
    current = tab.dataset.targetPanelId;
    const { scrollX, scrollY } = window;
    for (const report of reports) {
      if (report === source) continue;
      const other = tabs(report).find(
        (button) => button.dataset.targetPanelId === current
      );
      if (other && !other.hasAttribute("data-is-selected")) other.click();
    }
    // skrub focuses each clicked tab: give focus and scroll back to the user.
    tab.focus({ preventScroll: true });
    window.scrollTo(scrollX, scrollY);
  };
  for (const report of reports) {
    new MutationObserver(() => {
      const tab = selected(report);
      if (tab && tab.dataset.targetPanelId !== current) sync(report, tab);
    }).observe(report.shadowRoot, {
      subtree: true,
      attributes: true,
      attributeFilter: ["data-is-selected"],
    });
  }
}));
</script>
"""


def _write_split_reports(dataframe: Any, path: Path, title: str) -> None:
    """Write one page stacking a skrub report per split, with synced tabs.

    Args:
        dataframe: Table of extracted Globals across all splits.
        path: Destination HTML file within the viewer's report directory.
        title: Dataset and time-step label for the page.

    Returns:
        None.
    """
    import html  # noqa: PLC0415

    snippets = [
        _globals_table_report(
            dataframe[dataframe["split"] == split].reset_index(drop=True),
            f"{title} — {split}",
        ).html_snippet()
        for split in dataframe["split"].unique()
    ]
    page = (
        '<!DOCTYPE html>\n<html lang="en-US">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n"
        "<style>\n"
        'body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",'
        ' "Noto Sans", Helvetica, Arial, sans-serif; }\n'
        "@media (prefers-color-scheme: dark) { body { background: #202020; } }\n"
        "</style>\n</head>\n<body>\n<main>\n"
        + "\n".join(snippets)
        + "\n</main>\n"
        + _TAB_SYNC_SCRIPT
        + "</body>\n</html>\n"
    )
    path.write_text(page, encoding="utf-8")


def _selected_rows_yaml(prepared: Any, selected: set[tuple[str, str]]) -> str:
    """Format selected samples as a problem-definition split block.

    The text is indented by four spaces so it can be pasted as-is under
    ``train_split:`` or ``test_split:`` in a problem definition YAML.

    Args:
        prepared: :class:`~plaid.viewer.global_plots.PreparedGlobals`.
        selected: ``(split, sample_id)`` pairs to export.

    Returns:
        YAML lines in CSV order, grouped by split; empty when nothing is selected.
    """
    lines: list[str] = []
    for split in prepared.splits:
        ids = [sid for sid in prepared.sample_ids(split) if (split, sid) in selected]
        if ids:
            lines.append(f"    {split}:")
            lines.extend(f"    - {sid}" for sid in ids)
    return "\n".join(lines)


def _constraint_ranges(value: object) -> list[tuple[float, float]]:
    """Normalize a Plotly axis brush, including disjoint intervals.

    Args:
        value: One ``constraintrange`` value from a restyle event.

    Returns:
        List of inclusive numeric intervals; empty for a cleared brush.
    """
    if not isinstance(value, (list, tuple)) or not value:
        return []
    if (
        isinstance(value[0], (list, tuple))
        and value[0]
        and isinstance(value[0][0], (list, tuple))
    ):
        value = value[0]  # Plotly restyle wraps values once per trace.
    if isinstance(value[0], (list, tuple)):
        return [(float(low), float(high)) for low, high in value]
    low, high = value
    return [(float(low), float(high))]


def _parcoords_selected_rows(
    figure: Any, constraints: dict[int, object]
) -> set[tuple[str, str]]:
    """Find plotted samples inside all active parcoords axis brushes.

    Args:
        figure: Current Plotly figure with a single parcoords trace.
        constraints: Axis index to Plotly constraintrange (single or disjoint).

    Returns:
        Pairs of split and sample id for rows inside every constraint.
    """
    if not figure or not figure.data or figure.data[0].type != "parcoords":
        return set()
    trace = figure.data[0]
    ticktext = list(trace.line.colorbar.ticktext)
    selected = set()
    for index, sample_id in enumerate(trace.customdata):
        if all(
            any(low <= dimension.values[index] <= high for low, high in ranges)
            for axis, value in constraints.items()
            for dimension in [trace.dimensions[axis]]
            for ranges in [_constraint_ranges(value)]
        ):
            selected.add((ticktext[trace.line.color[index]], str(sample_id)))
    return selected


def _scatter_selected_rows(figure: Any, points: object) -> set[tuple[str, str]]:
    """Resolve Plotly-selected 1D/2D points against the current figure.

    Args:
        figure: Plotly scatter figure containing per-point sample identifiers.
        points: Plotly selected point indices with trace (curve) indices.

    Returns:
        Pairs of split name and sample id for valid plotted points.
    """
    selected: set[tuple[str, str]] = set()
    if figure is None or not isinstance(points, list):
        return selected
    for point in points:
        if not isinstance(point, dict):
            continue
        curve = point.get("curveNumber")
        index = point.get("pointNumber")
        if type(curve) is not int or type(index) is not int:
            continue
        if curve < 0 or curve >= len(figure.data):
            continue
        trace = figure.data[curve]
        if trace.type != "scatter" or index < 0 or index >= len(trace.customdata):
            continue
        selected.add((trace.name, str(trace.customdata[index])))
    return selected


def _update_view(server: Any, ctrl: Any) -> None:
    """Push the current VTK frame once the trame protocol is ready.

    ``build_server`` populates the initial state before ``Server.start`` creates
    the wslink protocol. Trame 4 raises ``ValueError`` when a remote-view update
    is requested during that window, whereas the view already schedules its own
    update on ``on_server_ready``.
    """
    if server.protocol:
        ctrl.view_update()


def _reroute_c_stderr() -> None:  # pragma: no cover - process fd manipulation
    """Permanently redirect the process's stderr file descriptor to /dev/null.

    VTK's CGNS reader and the underlying HDF5 library emit informational
    messages such as ``Mismatch in number of children and child IDs read``
    directly via ``fprintf(stderr, ...)``. Those are not routed through
    ``vtkOutputWindow`` and cannot be captured by a Python logger without
    hijacking file descriptor 2.

    To keep Python's ``sys.stderr`` functional (pytest, tracebacks, etc.) we
    save the current fd 2, reopen ``sys.stderr`` on top of the saved fd, and
    only *then* redirect fd 2 itself to ``/dev/null``. C libraries that
    write directly to ``stderr`` are silenced while Python ``print(...,
    file=sys.stderr)`` and logging handlers keep working.

    Installed once per process.
    """
    global _C_STDERR_REROUTED
    if _C_STDERR_REROUTED:
        return
    import sys  # noqa: PLC0415

    try:
        saved_fd = os.dup(2)
    except OSError:  # pragma: no cover - no fd 2
        return
    try:
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass
    try:
        sys.stderr = os.fdopen(saved_fd, "w", buffering=1)
    except OSError:  # pragma: no cover - defensive
        os.close(saved_fd)
        return
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 2)
    os.close(devnull_fd)
    _C_STDERR_REROUTED = True


def _install_vtk_log_router() -> None:
    """Route VTK / HDF5 warnings to the Python ``logger`` at DEBUG level.

    ``vtkCGNSReader`` (through HDF5) emits chatty but harmless warnings such
    as ``Mismatch in number of children and child IDs read`` when opening
    CGNS files that contain bases without zones (e.g. ``Global``). By default
    VTK writes those to ``stderr`` through a ``vtkOutputWindow``, which
    pollutes the trame server console. We redirect all VTK messages to the
    Python logger so users can opt in with ``PLAID_VIEWER_LOG=DEBUG``
    without any noise at INFO level.

    Installed once per process.
    """
    global _VTK_LOG_ROUTER_INSTALLED
    if _VTK_LOG_ROUTER_INSTALLED:
        return
    try:
        import vtk  # noqa: PLC0415
    except ImportError:
        return

    # ``vtkPythonStdStreamCaptureHelper`` is not available in every VTK wheel,
    # so we subclass ``vtkOutputWindow`` in Python and forward all messages.
    class _LoggingOutputWindow(vtk.vtkOutputWindow):  # type: ignore[misc]
        def DisplayText(self, text: str) -> None:  # noqa: N802 - VTK API
            logger.debug("vtk: %s", text.rstrip())

        def DisplayErrorText(self, text: str) -> None:  # noqa: N802 - VTK API
            logger.debug("vtk error: %s", text.rstrip())

        def DisplayWarningText(self, text: str) -> None:  # noqa: N802 - VTK API
            logger.debug("vtk warning: %s", text.rstrip())

        def DisplayGenericWarningText(  # noqa: N802 - VTK API
            self, text: str
        ) -> None:
            logger.debug("vtk warning: %s", text.rstrip())

        def DisplayDebugText(self, text: str) -> None:  # noqa: N802 - VTK API
            logger.debug("vtk debug: %s", text.rstrip())

    vtk.vtkOutputWindow.SetInstance(_LoggingOutputWindow())
    # Also silence VTK's own warning channel entirely; the logger now owns it.
    vtk.vtkObject.GlobalWarningDisplayOff()
    # VTK 9 routes most reader warnings (e.g. CGNS ``Mismatch in number of
    # children and child IDs read``) through loguru via ``vtkLogger``, which
    # writes to stderr independently from ``vtkOutputWindow``. Silence that
    # channel as well so the server console stays clean.
    if hasattr(vtk, "vtkLogger"):
        try:
            vtk.vtkLogger.SetStderrVerbosity(vtk.vtkLogger.VERBOSITY_OFF)
        except AttributeError:
            # Some VTK builds expose ``vtkLogger`` but not this verbosity API.
            # Ignore to keep compatibility and continue without hard failure.
            pass
    _VTK_LOG_ROUTER_INSTALLED = True


@contextlib.contextmanager
def _silence_stderr():
    """Temporarily redirect file descriptor 2 to ``/dev/null``.

    Needed around ``vtkCGNSReader`` updates because the CGNS C library
    writes messages such as ``Mismatch in number of children and child IDs
    read`` directly to ``stderr`` (via ``fprintf``), bypassing VTK's
    ``vtkOutputWindow`` and therefore our Python logger override.
    """
    try:
        saved = os.dup(2)
    except OSError:  # pragma: no cover - no fd 2 (unlikely)
        yield
        return
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull_fd)


# ---------------------------------------------------------------------------
# VTK helpers
# ---------------------------------------------------------------------------


def _enable_all_selections(cgns_reader) -> None:
    """Enable every base / point / cell array known to a ``vtkCGNSReader``.

    ``vtkCGNSReader`` selections are OFF by default for arrays (and for
    any base beyond the first one) so the VTK output would otherwise miss
    half of the data. We enable everything after ``UpdateInformation`` so
    the UI can expose it to the user.
    """
    cgns_reader.UpdateInformation()
    cgns_reader.EnableAllBases()
    cgns_reader.EnableAllPointArrays()
    cgns_reader.EnableAllCellArrays()


def _disable_bases_on_reader(reader, base_names: list[str]) -> None:
    """Disable the given bases on the reader's base selection.

    Keeps every other base enabled. Useful to hide zone-less CGNS bases
    from ``vtkCGNSReader`` which otherwise logs ``No zones in base ...``
    warnings on every update.
    """
    cgns = _cgns_reader_of(reader)
    selection = cgns.GetBaseSelection()
    for name in base_names:
        if selection.ArrayExists(name):
            selection.DisableArray(name)
    cgns.Modified()


def _load_reader(cgns_path: Path):
    """Return a ready-to-use VTK reader for ``cgns_path``.

    For a ``.cgns.series`` sidecar, the reader is wrapped in
    ``vtkCGNSFileSeriesReader`` so ParaView's time controls work out of the
    box. (Note: the generic ``vtkFileSeriesReader`` is not exposed by the
    ``vtk`` PyPI wheel, only the CGNS-specialised series reader is.)

    All bases, point arrays and cell arrays are enabled by default; the
    side drawer lets the user narrow the selection later.
    """
    import vtk  # noqa: PLC0415

    if cgns_path.suffix == ".series":
        payload = json.loads(cgns_path.read_text())
        entries = sorted(
            payload.get("files", []),
            key=lambda entry: float(entry.get("time", 0.0)),
        )
        base_dir = cgns_path.parent
        inner = vtk.vtkCGNSReader()
        series = vtk.vtkCGNSFileSeriesReader()
        series.SetReader(inner)
        for entry in entries:
            series.AddFileName(str((base_dir / entry["name"]).resolve()))
        # ``vtkCGNSFileSeriesReader`` does not expose per-entry time setters:
        # the timestep values are read from each CGNS file itself when the
        # series reader pulls information from the underlying reader.
        series.UpdateInformation()
        inner.EnableAllBases()
        inner.EnableAllPointArrays()
        inner.EnableAllCellArrays()
        # Do not call Update() here: the caller disables zone-less bases
        # first (see ``_refresh_sample_view``) to avoid ``vtkCGNSReader``
        # logging ``No zones in base ...`` warnings. The pipeline's
        # ``_apply_base_selection`` triggers the first Update().
        return series

    reader = vtk.vtkCGNSReader()
    reader.SetFileName(str(cgns_path))
    _enable_all_selections(reader)
    return reader


def _cgns_reader_of(reader):
    """Return the underlying ``vtkCGNSReader`` for a plain or series reader."""
    if hasattr(reader, "GetReader"):
        return reader.GetReader()
    return reader


def _selection_names(selection) -> list[str]:
    """Return the array names exposed by a ``vtkDataArraySelection``."""
    return [selection.GetArrayName(i) for i in range(selection.GetNumberOfArrays())]


def _reader_bases_and_fields(reader) -> tuple[list[str], list[str], list[str]]:
    """Return ``(bases, point_fields, cell_fields)`` exposed by the reader."""
    cgns = _cgns_reader_of(reader)
    bases = _selection_names(cgns.GetBaseSelection())
    point_fields = _selection_names(cgns.GetPointDataArraySelection())
    cell_fields = _selection_names(cgns.GetCellDataArraySelection())
    return bases, point_fields, cell_fields


def _advance_reader_time(reader, time_value: float) -> None:
    """Ask a VTK reader to update to the given time value.

    Works both on a plain ``vtkCGNSReader`` (static sample, no-op on the
    reader itself) and on a ``vtkCGNSFileSeriesReader`` wrapping it. We call
    ``UpdateTimeStep`` when available and otherwise fall back to the
    executive's ``SetUpdateTimeStep`` API. Any failure is logged but does
    not propagate to the UI.
    """
    try:
        with _silence_stderr():
            update_time_step = getattr(reader, "UpdateTimeStep", None)
            if callable(update_time_step):
                update_time_step(time_value)
            else:
                executive = reader.GetExecutive()
                executive.SetUpdateTimeStep(0, time_value)
            reader.Update()
    except Exception as exc:  # noqa: BLE001 - defensive, VTK may be strict
        logger.warning("Failed to advance reader to time %s: %s", time_value, exc)


def _apply_base_selection(reader, active_bases: list[str]) -> None:
    """Enable exactly ``active_bases`` on the reader's base selection."""
    cgns = _cgns_reader_of(reader)
    selection = cgns.GetBaseSelection()
    selection.DisableAllArrays()
    for name in active_bases:
        selection.EnableArray(name)
    cgns.Modified()
    with _silence_stderr():
        reader.Update()


def _named_vector_groups(attributes) -> dict[str, tuple[str, str, str]]:
    """Find scalar XYZ triplets differing only at an axis token.

    Accept standalone axis tokens and CamelCase boundaries, including internal
    tokens (``U_X_error``, ``DisplacementX_error``, ``XVelocity``). Require all
    three axes, identical spelling elsewhere, and matching tuple counts. Never
    replace native arrays or infer vectors from arbitrary letters within words.
    """
    names = {
        attributes.GetArrayName(i)
        for i in range(attributes.GetNumberOfArrays())
        if attributes.GetArray(i) is not None
        and attributes.GetArray(i).GetNumberOfComponents() == 1
    }
    candidates: dict[str, set[tuple[str, str, str]]] = {}
    for name in sorted(names):
        for index, char in enumerate(name):
            if char not in "Xx":
                continue
            before, after = name[:index], name[index + 1 :]
            left_boundary = not before or not before[-1].isalnum()
            right_boundary = not after or not after[0].isalnum()
            token = left_boundary and right_boundary
            camel = char == "X" and (
                (
                    bool(before)
                    and before[-1].islower()
                    and (right_boundary or after[0].isupper())
                )
                or (left_boundary and bool(after) and after[0].isupper())
            )
            if not (token or camel):
                continue
            axes = "XYZ" if char == "X" else "xyz"
            components = tuple(before + axis + after for axis in axes)
            if not all(component in names for component in components):
                continue
            if (
                len({attributes.GetArray(c).GetNumberOfTuples() for c in components})
                != 1
            ):
                continue
            stem = before + after
            if before and after and before[-1] == after[0] and not before[-1].isalnum():
                stem = before + after[1:]
            stem = stem.strip("_-. ") or "Vector"
            label = f"{stem} (norm)"
            if attributes.GetAbstractArray(label) is None:
                candidates.setdefault(label, set()).add(components)
    return {
        label: next(iter(groups))
        for label, groups in candidates.items()
        if len(groups) == 1
    }


def _named_vector_array(attributes, label):
    """Build a float vector from scalar components for the current frame."""
    import numpy as np  # noqa: PLC0415
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy  # noqa: PLC0415

    components = _named_vector_groups(attributes).get(label)
    if components is None:
        return None
    values = np.column_stack(
        [
            vtk_to_numpy(attributes.GetArray(name)).astype(float, copy=False)
            for name in components
        ]
    )
    array = numpy_to_vtk(values, deep=True)
    array.SetName(label)
    return array


def _with_named_vector(dataset, field, association):
    """Make a shallow display copy with one virtual vector; never edit input."""
    if dataset is None:
        return None
    result = dataset.NewInstance()
    result.ShallowCopy(dataset)
    if hasattr(dataset, "GetNumberOfBlocks"):
        for index in range(dataset.GetNumberOfBlocks()):
            result.SetBlock(
                index, _with_named_vector(dataset.GetBlock(index), field, association)
            )
        return result
    getter = "GetPointData" if association == "point" else "GetCellData"
    if hasattr(dataset, getter):
        array = _named_vector_array(getattr(dataset, getter)(), field)
        if array is not None:
            getattr(result, getter)().AddArray(array)
    return result


def _field_array_options(attributes) -> dict[str, tuple[str, int]]:
    """Map selectable field names to source arrays and component indices.

    Args:
        attributes: VTK point or cell data attributes.

    Returns:
        Field names mapped to array names and component indices; -1 selects
        magnitude. Native array names take precedence over component aliases.
        VTK's named ``dummy`` padding component is not exposed.
    """
    options = {
        attributes.GetArrayName(i): (attributes.GetArrayName(i), -1)
        for i in range(attributes.GetNumberOfArrays())
    }
    for name in list(options):
        array = attributes.GetArray(name)
        if array is None or array.GetNumberOfComponents() <= 1:
            continue
        for component in range(array.GetNumberOfComponents()):
            label = array.GetComponentName(component)
            if label == "dummy":
                continue
            label = label or str(component)
            options.setdefault(f"{name}_{label}", (name, component))
    for label in _named_vector_groups(attributes):
        options.setdefault(label, (label, -1))
    return options


def _list_point_and_cell_fields(dataset) -> tuple[list[str], list[str]]:
    """Return the point and cell field names available on ``dataset``."""
    point_fields: set[str] = set()
    cell_fields: set[str] = set()

    def _visit(obj):
        if obj is None:
            return
        if hasattr(obj, "GetNumberOfBlocks"):
            for i in range(obj.GetNumberOfBlocks()):
                _visit(obj.GetBlock(i))
            return
        pd = obj.GetPointData() if hasattr(obj, "GetPointData") else None
        cd = obj.GetCellData() if hasattr(obj, "GetCellData") else None
        if pd is not None:
            point_fields.update(_field_array_options(pd))
        if cd is not None:
            cell_fields.update(_field_array_options(cd))

    _visit(dataset)
    return sorted(point_fields), sorted(cell_fields)


def _resolve_field_selection(dataset, field: str, association: str) -> tuple[str, int]:
    """Resolve a field alias before geometry filters discard component names.

    Args:
        dataset: Reader output, possibly a nested multiblock dataset.
        field: Selected native array name or component alias.
        association: ``point`` or ``cell`` data association.

    Returns:
        Source array name and component index, or -1 for magnitude.
    """
    if dataset is not None:
        if hasattr(dataset, "GetNumberOfBlocks"):
            for index in range(dataset.GetNumberOfBlocks()):
                selection = _resolve_field_selection(
                    dataset.GetBlock(index), field, association
                )
                if selection != (field, -1):
                    return selection
        else:
            attributes = (
                dataset.GetPointData()
                if association == "point"
                else dataset.GetCellData()
            )
            return _field_array_options(attributes).get(field, (field, -1))
    return field, -1


def _compute_field_range(
    dataset, field_name: str, association: str
) -> tuple[float, float]:
    """Return the (min, max) range of ``field_name`` across ``dataset``."""
    lo = float("inf")
    hi = float("-inf")

    def _visit(obj):
        nonlocal lo, hi
        if obj is None:
            return
        if hasattr(obj, "GetNumberOfBlocks"):
            for i in range(obj.GetNumberOfBlocks()):
                _visit(obj.GetBlock(i))
            return
        data = obj.GetPointData() if association == "point" else obj.GetCellData()
        if data is None:
            return
        selection = _field_array_options(data).get(field_name)
        if selection is None:
            return
        array_name, component = selection
        arr = data.GetArray(array_name)
        if arr is None:
            arr = _named_vector_array(data, array_name)
        if arr is None:
            return
        r = arr.GetRange(component)
        lo = min(lo, r[0])
        hi = max(hi, r[1])

    _visit(dataset)
    if lo == float("inf"):
        return 0.0, 1.0
    return lo, hi


def _resolve_color_limit(
    mode: str,
    field_value: float,
    displayed: object,
    previous: float | None,
    *,
    is_min: bool,
) -> float:
    """Resolve one color limit independently of the other.

    Args:
        mode: Dynamic, Fix, or Grow only.
        field_value: Current field minimum or maximum.
        displayed: Value entered or currently displayed in the text field.
        previous: Previously applied limit, if any.
        is_min: Whether this is the lower limit.

    Returns:
        The finite limit to apply to the color map.

    Raises:
        ValueError: If a fixed value is not a finite number.
    """
    if mode == "Fix":
        try:
            value = float(displayed)
        except (TypeError, ValueError) as exc:
            raise ValueError("Enter a finite numeric color limit") from exc
        if not math.isfinite(value):
            raise ValueError("Enter a finite numeric color limit")
        return value
    if mode == "Grow only" and previous is not None:
        return min(previous, field_value) if is_min else max(previous, field_value)
    return field_value


def _show_scalar_bar_for_field(
    scalar_bar, lut, field_name: str, association: str, iso_contour: bool = False
) -> None:
    """Display ``scalar_bar`` as the legend for the active coloured field."""
    scalar_bar.SetLookupTable(lut)
    scalar_bar.SetTitle(f"{field_name} ({association})")
    # One label per band boundary, so each value marks a colour change.
    scalar_bar.SetNumberOfLabels(
        ISO_CONTOUR_LEVELS + 1 if iso_contour else _DEFAULT_SCALAR_BAR_LABELS
    )
    scalar_bar.SetVisibility(True)


def _hide_scalar_bar(scalar_bar) -> None:
    """Hide ``scalar_bar`` when no scalar field is currently coloured."""
    scalar_bar.SetVisibility(False)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class _VtkPipeline:  # pragma: no cover - requires real VTK rendering/display stack
    """Minimal reader -> (cut) -> (threshold) -> geometry -> actor pipeline."""

    def __init__(self) -> None:
        import vtk  # noqa: PLC0415

        self.render_window = vtk.vtkRenderWindow()
        # Off-screen rendering is required on headless servers (no X
        # display). It does not prevent the interactor from receiving
        # events forwarded from the browser by ``VtkRemoteView``: the
        # events are dispatched to the interactor style, which mutates
        # the server-side camera before the next frame is streamed.
        self.render_window.OffScreenRenderingOn()
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.12, 0.12, 0.14)
        self.render_window.AddRenderer(self.renderer)
        self.interactor = vtk.vtkRenderWindowInteractor()
        self.interactor.SetRenderWindow(self.render_window)
        # Without an explicit interactor style, ``vtkRenderWindowInteractor``
        # does not translate mouse events into camera manipulation, so the
        # remote view appears frozen in the browser even though events are
        # correctly forwarded. ``vtkInteractorStyleTrackballCamera`` is the
        # standard ParaView-like style (LMB rotate, MMB pan, wheel zoom).
        interactor_style = vtk.vtkInteractorStyleTrackballCamera()
        self.interactor.SetInteractorStyle(interactor_style)
        self.interactor.Initialize()
        self._interactor_style = interactor_style  # keep a reference alive

        # ParaView-like orientation marker anchored in the bottom-left corner.
        # The widget is attached to the server-side interactor so it is rendered
        # directly into the frames streamed by ``VtkRemoteView``.
        self.axes_actor = vtk.vtkAxesActor()
        self.orientation_marker = vtk.vtkOrientationMarkerWidget()
        self.orientation_marker.SetOrientationMarker(self.axes_actor)
        self.orientation_marker.SetInteractor(self.interactor)
        self.orientation_marker.SetViewport(0.0, 0.0, 0.18, 0.18)
        self.orientation_marker.SetEnabled(1)
        self.orientation_marker.InteractiveOff()

        self.reader = None
        self.actor = vtk.vtkActor()
        # Gouraud shading (per-vertex normals interpolated across the
        # triangle) looks noticeably smoother than flat shading on curved
        # surfaces. Combined with a ``vtkPolyDataNormals`` step below, it
        # gives a nice continuous lighting on CFD meshes without changing
        # the geometry.
        self.actor.GetProperty().SetInterpolationToGouraud()
        self.mapper = vtk.vtkCompositePolyDataMapper()
        self.actor.SetMapper(self.mapper)
        self.renderer.AddActor(self.actor)

        self.lut = vtk.vtkLookupTable()
        self.lut.SetHueRange(0.667, 0.0)  # blue -> red
        self.lut.Build()

        # Colour legend for the selected point/cell field. It stays hidden
        # until scalar colouring is enabled by the field dropdown.
        self.scalar_bar = vtk.vtkScalarBarActor()
        self.scalar_bar.SetLookupTable(self.lut)
        self.scalar_bar.SetNumberOfLabels(_DEFAULT_SCALAR_BAR_LABELS)
        self.scalar_bar.SetPosition(0.88, 0.08)
        self.scalar_bar.SetWidth(0.1)
        self.scalar_bar.SetHeight(0.35)
        self.scalar_bar.GetTitleTextProperty().SetColor(1.0, 1.0, 1.0)
        self.scalar_bar.GetLabelTextProperty().SetColor(1.0, 1.0, 1.0)
        self.scalar_bar.GetTitleTextProperty().SetFontSize(18)
        self.scalar_bar.GetLabelTextProperty().SetFontSize(18)
        _hide_scalar_bar(self.scalar_bar)
        self.renderer.AddViewProp(self.scalar_bar)

        self._current_dataset = None
        self.camera_initialized = False

    def load(self, cgns_path: Path) -> None:
        """Load a new CGNS/series file without moving the current camera."""
        self.reader = _load_reader(cgns_path)

    def update(
        self,
        *,
        field: str | None,
        association: str,
        cmap: str,
        show_edges: bool,
        color_range: tuple[float, float],
        iso_contour: bool = False,
    ) -> None:
        """Rebuild the downstream pipeline with the current options."""
        if self.reader is None:
            return
        import vtk  # noqa: PLC0415

        pipeline_output = self.reader.GetOutputPort()
        if field is not None:
            # Add derived arrays before geometry extraction, preserving block
            # boundaries and keeping the reader's data/files untouched.
            display = _with_named_vector(
                self.reader.GetOutputDataObject(0), field, association
            )
            producer = vtk.vtkTrivialProducer()
            producer.SetOutput(display)
            pipeline_output = producer.GetOutputPort()

        geom = vtk.vtkCompositeDataGeometryFilter()
        geom.SetInputConnection(pipeline_output)
        geom.Update()
        self._current_dataset = geom.GetOutput()
        self.mapper.SetInputConnection(geom.GetOutputPort())

        if field is not None:
            array_name, component = _resolve_field_selection(
                self.reader.GetOutputDataObject(0), field, association
            )
            self.mapper.SelectColorArray(array_name)

            if association == "point":
                self.mapper.SetScalarModeToUsePointFieldData()
            else:
                self.mapper.SetScalarModeToUseCellFieldData()
            self.mapper.SetColorModeToMapScalars()
            self.mapper.ScalarVisibilityOn()
            lo, hi = color_range
            n_colors = ISO_CONTOUR_LEVELS if iso_contour else CONTINUOUS_COLORS
            # Colour per pixel from the interpolated value, so iso-contour
            # boundaries are smooth lines crossing elements, not jagged edges.
            self.mapper.SetInterpolateScalarsBeforeMapping(bool(iso_contour))
            self.lut = _build_lut(cmap, lo, hi, n_colors)
            if component < 0:
                self.lut.SetVectorModeToMagnitude()
            else:
                self.lut.SetVectorModeToComponent()
                self.lut.SetVectorComponent(component)
            self.mapper.SetLookupTable(self.lut)
            self.mapper.SetScalarRange(lo, hi)
            _show_scalar_bar_for_field(
                self.scalar_bar, self.lut, field, association, iso_contour
            )
        else:
            self.mapper.ScalarVisibilityOff()
            _hide_scalar_bar(self.scalar_bar)

        self.actor.GetProperty().SetEdgeVisibility(bool(show_edges))
        self.actor.GetProperty().SetLineWidth(1.0)

    def reset_camera(self) -> None:
        """Reset the camera to the default view orientation and framing.

        ``vtkRenderer.ResetCamera()`` only adjusts the camera *distance*
        so the current actor fits in the viewport; it leaves the camera
        orientation (position direction, view up) untouched. To match the
        first-load behaviour after the user has rotated the scene, we
        also reset the orientation to the VTK defaults (looking down
        ``-Z`` with ``+Y`` up) before reframing.
        """
        camera = self.renderer.GetActiveCamera()
        camera.SetPosition(0.0, 0.0, 1.0)
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetViewUp(0.0, 1.0, 0.0)
        camera.SetViewAngle(30.0)
        self.renderer.ResetCamera()
        self.camera_initialized = True


def _build_lut(cmap: str, lo: float, hi: float, n_colors: int = CONTINUOUS_COLORS):
    """Build a ``vtkLookupTable`` sampling a matplotlib colormap.

    A small ``n_colors`` splits the range into equal bands of solid colour.
    Unknown names fall back to a blue-to-red hue ramp.
    """
    import vtk  # noqa: PLC0415

    lut = vtk.vtkLookupTable()
    lut.SetTableRange(lo, hi)
    lut.SetNumberOfColors(n_colors)
    if cmap not in _COLORMAPS:
        lut.SetHueRange(0.667, 0.0)
        lut.Build()
        return lut
    import matplotlib  # noqa: PLC0415

    colormap = matplotlib.colormaps[cmap].resampled(n_colors)
    lut.Build()
    for index in range(n_colors):
        lut.SetTableValue(index, *colormap(index))
    return lut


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
    from trame.ui.vuetify3 import SinglePageWithDrawerLayout  # noqa: PLC0415
    from trame.widgets import html  # noqa: PLC0415
    from trame.widgets import plotly as plotly_widgets  # noqa: PLC0415
    from trame.widgets import vtk as vtk_widgets  # noqa: PLC0415
    from trame.widgets import vuetify3 as v3  # noqa: PLC0415

    _install_vtk_log_router()

    server = get_server(client_type="vue3")
    state, ctrl = server.state, server.controller

    # Register a report-only static route before the trame server starts.
    # The cache root is ephemeral and its contents disappear on shutdown.
    report_dir = artifact_service._cache_root / "skrub_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_route = f"/plaid-skrub-{secrets.token_urlsafe(24)}"
    server.serve[report_route] = str(report_dir)
    report_path: Path | None = None
    report_generation = {"value": 0}
    # CSV exports are streamed on request instead of being encoded as data
    # URLs in the shared state (wide Globals produce gigabytes of CSV).
    csv_route = f"/plaid-globals-csv-{secrets.token_urlsafe(24)}"
    csv_exports: dict[str, Any] = {}

    @ctrl.add("on_server_bind")
    def _bind_csv_route(wslink_server: Any) -> None:
        from aiohttp import web  # noqa: PLC0415

        async def _csv(request: Any) -> Any:
            export = csv_exports.get(request.match_info["name"])
            if export is None:
                raise web.HTTPNotFound()
            chunks, filename = export()
            return await _stream_csv(request, chunks, filename)

        wslink_server.app.router.add_get(f"{csv_route}/{{name}}", _csv)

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
    # Column-wise Globals of the last extraction (``PreparedGlobals``).
    prepared_globals: Any = None
    # Time step ("first" or "last") the current ``prepared_globals`` came from.
    extracted_time_step = ""
    # Plots are only drawn by the "Draw plot" button: any change to the plot
    # configuration clears the current figure instead of redrawing it, so a
    # heavy configuration is never rendered by accident.
    state.setdefault("explore_plot_requested", False)
    state.setdefault("explore_plot_message", "")
    explore_plot_figure: object | None = None
    explore_constraints: dict[int, object] = {}
    explore_selected_points: set[tuple[str, str]] = set()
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
        pipeline.reader = None
        pipeline.mapper.RemoveAllInputConnections(0)
        pipeline.mapper.ScalarVisibilityOff()
        _hide_scalar_bar(pipeline.scalar_bar)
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
            pipeline.reader = None
            pipeline.mapper.RemoveAllInputConnections(0)
            pipeline.mapper.ScalarVisibilityOff()
            _hide_scalar_bar(pipeline.scalar_bar)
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
            pipeline.reader = None
            pipeline.mapper.RemoveAllInputConnections(0)
            pipeline.mapper.ScalarVisibilityOff()
            _hide_scalar_bar(pipeline.scalar_bar)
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

    def _discard_globals() -> None:
        """Drop the extracted Globals and everything derived from them."""
        nonlocal prepared_globals
        _reset_globals_outputs()
        state.explore_compare_splits = False
        prepared_globals = None
        state.explore_splits = []
        state.explore_names = []
        state.explore_selected_globals = []
        state.explore_filtered_names = []
        state.explore_label_names = []
        state.explore_filtered_label_names = []
        state.explore_has_plot = False
        state.explore_status = "Click Extract Globals to load all splits."

    @state.change("dataset_id")
    def _on_dataset(**_: object) -> None:
        state.paraview_status = ""
        _discard_globals()
        state.explore_global_filter = ""
        state.explore_global_filter_error = ""
        _refresh_available_features()
        _refresh_splits()

    @state.change("explore_time_step")
    def _on_time_step(**_: object) -> None:
        # Extraction is slow, so it is never re-run automatically: the stale
        # Globals are dropped until the user clicks Extract Globals again.
        _discard_globals()

    def _clear_globals_report() -> None:
        """Remove the previous report and invalidate its browser link."""
        nonlocal report_path
        # Reports still being written for an older selection are discarded.
        report_generation["value"] += 1
        state.explore_report_url = ""
        state.explore_report_error = ""
        if report_path is not None:
            report_path.unlink(missing_ok=True)
            report_path = None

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
        from plaid.viewer.global_plots import iter_globals_csv  # noqa: PLC0415

        prepared = prepared_globals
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
        if prepared_globals is None:
            return []
        return _report_columns(
            list(state.explore_selected_globals or []), prepared_globals.text_names
        )

    def _refresh_selected_globals() -> None:
        """Propagate the shared Global selection to axes and exports."""
        names = list(state.explore_names or [])
        selected = list(state.explore_selected_globals or [])
        # Scatter axes are chosen among the checked Globals (all when none is
        # checked, as computed in the X/Y/Z selects); keep them valid.
        axis_names = selected or names
        for key, index in (("explore_x", 0), ("explore_y", 1), ("explore_z", 2)):
            if state[key] not in axis_names:
                state[key] = axis_names[index] if len(axis_names) > index else None
        state.explore_columns_csv_url = (
            _publish_csv("columns", None, _selected_columns()) if selected else ""
        )
        state.explore_report_blocker = _report_blocker(
            selected, prepared_globals.text_names if prepared_globals else []
        )
        # A report always reflects the selection it was generated from.
        _clear_globals_report()

    def _reset_globals_outputs() -> None:
        """Invalidate the plot, selections and exports of the last extraction."""
        nonlocal explore_plot_figure
        _clear_globals_report()
        csv_exports.clear()
        explore_plot_figure = None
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
        with state:
            state.explore_status = message

    async def _extract_globals_task(dataset_id: str, time_step: str) -> None:
        """Read and prepare Globals off the event loop, then publish them.

        Wide datasets take tens of seconds to read; running in a worker
        thread keeps the interface responsive and lets it display progress.
        """
        nonlocal prepared_globals, extracted_time_step
        from plaid.viewer.global_plots import prepare_globals  # noqa: PLC0415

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
            if state.dataset_id != dataset_id or state.explore_time_step != time_step:
                # The user switched datasets or time step meanwhile.
                state.explore_status = "Click Extract Globals to load all splits."
                return
            prepared_globals = prepared
            extracted_time_step = time_step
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
        nonlocal prepared_globals
        if state.explore_extracting:
            return
        _reset_globals_outputs()
        if not state.dataset_id or state.is_streaming:
            state.explore_status = (
                "Globals exploration is unavailable for streaming datasets."
            )
            return
        prepared_globals = None
        state.explore_extracting = True
        state.explore_status = "Extracting Globals from all splits..."
        asynchronous.create_task(
            _extract_globals_task(state.dataset_id, state.explore_time_step)
        )

    async def _globals_report_task(
        dataset_id: str, title: str, per_split: bool
    ) -> None:
        """Write the skrub report in a worker thread and publish its link."""
        nonlocal report_path
        from plaid.viewer.global_plots import globals_dataframe  # noqa: PLC0415

        prepared = prepared_globals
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
                or prepared_globals is not prepared
                or state.dataset_id != dataset_id
            ):
                # Superseded by a new extraction or Global selection.
                path.unlink(missing_ok=True)
                return
            report_path = path
            state.explore_report_url = f"{report_route.lstrip('/')}/{path.name}"

    def _start_globals_report(per_split: bool) -> None:
        """Build the skrub report of the selected Globals on request."""
        if (
            prepared_globals is None
            or state.explore_report_running
            or not state.explore_selected_globals
            or state.explore_report_blocker
        ):
            return
        _clear_globals_report()
        state.explore_report_running = True
        title = f"{state.dataset_id} — {extracted_time_step} timestep"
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
        if prepared_globals is None:
            return
        if state.explore_plot in ("1D", "2D"):
            selected = explore_selected_points
        elif (
            state.explore_plot == "parallel"
            and state.explore_parallel_mode == "parcoords"
            and explore_constraints
        ):
            selected = _parcoords_selected_rows(
                explore_plot_figure, explore_constraints
            )
        else:
            return
        if selected:
            state.explore_selected_count = len(selected)
            state.explore_selected_yaml = _selected_rows_yaml(
                prepared_globals, selected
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
            _scatter_selected_rows(explore_plot_figure, points)
        )
        _refresh_selected_csv()

    @ctrl.set("scatter_click")
    def _scatter_click(points: object) -> None:
        """Toggle a clicked 1D/2D point in the CSV selection."""
        if state.explore_plot not in ("1D", "2D"):
            return
        for row in _scatter_selected_rows(explore_plot_figure, points):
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
        if prepared_globals is not None:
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
        nonlocal explore_plot_figure
        explore_constraints.clear()
        explore_selected_points.clear()
        explore_plot_figure = None
        state.explore_selected_csv_url = ""
        state.explore_has_selection = False
        state.explore_selected_count = 0
        state.explore_selected_yaml = ""
        state.explore_plot_message = ""
        if prepared_globals is None:
            state.explore_has_plot = False
            return
        from plaid.viewer.global_plots import build_globals_figure  # noqa: PLC0415

        splits = list(state.explore_splits or [])
        blocker = _plot_blocker(
            state.explore_plot,
            state.explore_parallel_mode,
            list(state.explore_selected_globals or []),
            sum(len(prepared_globals.sample_ids(split)) for split in splits),
        )
        if blocker:
            state.explore_has_plot = False
            state.explore_plot_message = blocker
            return
        axes = [state.explore_x, state.explore_y, state.explore_z]
        try:
            figure = build_globals_figure(
                prepared_globals,
                splits,
                state.explore_plot,
                axes,
                state.explore_label if state.explore_labels else None,
                parallel_fields=list(state.explore_selected_globals or []),
                parallel_mode=state.explore_parallel_mode,
            )
            state.explore_has_plot = False
            if figure is not None:
                explore_plot_figure = figure
                explore_figure.update(figure)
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
        nonlocal explore_plot_figure
        if not state.explore_plot_requested:
            return
        state.explore_plot_requested = False
        explore_plot_figure = None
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
        if not state.allow_dataset_change:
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
        dataset_id = state.dataset_id
        if not dataset_id or dataset_id not in (state.local_dataset_ids or []):
            state.paraview_status = "Select a local dataset first."
            return
        try:
            # Re-discover rather than trusting a browser-supplied dataset id
            # as a filesystem path (or the editable datasets-root text field).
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

    def _reload_dataset_list() -> None:
        """Re-discover datasets under the (possibly new) datasets root."""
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
        if state.allow_dataset_change:
            active_ids = hub_ids if state.source_tab == "hub" else local_ids
            state.dataset_id = active_ids[0] if active_ids else None
        elif state.dataset_id not in new_ids:
            state.dataset_id = _select_initial_dataset_id(
                dataset_service._config.initial_dataset_id,
                local_ids,
                hub_ids,
            )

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
        if not state.allow_root_change:
            return
        raw = (state.datasets_root_text or "").strip()
        if not raw:
            try:
                dataset_service.set_datasets_root(None)
            except Exception as exc:  # noqa: BLE001
                state.status = f"Failed to clear datasets root: {exc}"
                return
            _reload_dataset_list()
            state.status = "Datasets root cleared."
            return
        try:
            resolved = dataset_service.set_datasets_root(raw)
        except Exception as exc:  # noqa: BLE001
            state.status = f"Invalid datasets root: {exc}"
            return
        state.datasets_root_text = str(resolved) if resolved else ""
        _reload_dataset_list()
        state.status = f"Datasets root set to {resolved}"

    def _load_browse_view(path: str | None) -> None:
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
        if not state.allow_root_change:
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
        if not state.allow_root_change:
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
        if state.allow_dataset_change and normalised in (state.dataset_ids or []):
            state.dataset_id = normalised
        state.status = f"Streaming from {normalised}"

    @ctrl.set("remove_hub_repo")
    def _remove_hub_repo(repo_id: str) -> None:
        """Unregister a previously added hub repo."""
        if not state.allow_root_change:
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

    with SinglePageWithDrawerLayout(server) as layout:
        layout.title.set_text("Dataset Viewer")

        with layout.drawer as drawer:
            # Wider drawer to accommodate long CGNS feature paths such as
            # ``Base_2_2/Zone/FlowSolution/Pressure`` without wrapping.
            drawer.width = 460
            with v3.VContainer(classes="pa-2"):
                # Source-selection tabs: pick between a local datasets
                # root (``init_from_disk``) and Hugging Face Hub streaming
                # (``init_streaming_from_hub``). The tabs only drive which
                # form is rendered; registered datasets from either
                # source always land in ``dataset_ids`` together. The root
                # controls can be hidden independently of dataset selection.

                with html.Div(
                    classes="rounded-lg border pa-2 mb-3",
                    v_if=("allow_root_change || allow_dataset_change",),
                ):
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "Select Datasets root and Dataset to load",
                            classes="text-subtitle-2 mb-1",
                        )
                    with html.Div(v_if=("allow_root_change",), classes="mb-2"):
                        with v3.VTabs(
                            v_model=("source_tab",),
                            density="compact",
                            grow=True,
                            classes="mb-2",
                        ):
                            v3.VTab("Local", value="local")
                            v3.VTab("Hub", value="hub")
                        # Local datasets root form.
                        with html.Div(v_if=("source_tab === 'local'",)):
                            with html.Div(classes="d-flex align-center"):
                                v3.VTextField(
                                    label="Datasets root",
                                    v_model=("datasets_root_text",),
                                    density="compact",
                                    hide_details=True,
                                    placeholder="/absolute/path/to/datasets",
                                    classes="mr-2",
                                    clearable=True,
                                    __events=[("keyup_enter", "keyup.enter")],
                                    keyup_enter=ctrl.apply_datasets_root,
                                )
                                v3.VBtn(
                                    icon="mdi-folder-open",
                                    click=ctrl.open_browse_dialog,
                                    density="compact",
                                    variant="tonal",
                                    classes="mr-1",
                                )
                                v3.VBtn(
                                    icon="mdi-check",
                                    click=ctrl.apply_datasets_root,
                                    density="compact",
                                    variant="tonal",
                                    color="primary",
                                )
                        # Hugging Face Hub streaming form.
                        with html.Div(v_if=("source_tab === 'hub'",)):
                            with html.Div(classes="d-flex align-center"):
                                v3.VTextField(
                                    label="Hugging Face Hub dataset",
                                    v_model=("hub_repo_input",),
                                    density="compact",
                                    hide_details=True,
                                    placeholder="namespace/name",
                                    prepend_inner_icon="mdi-cloud-download",
                                    classes="mr-2",
                                    clearable=True,
                                    __events=[("keyup_enter", "keyup.enter")],
                                    keyup_enter=ctrl.add_hub_repo,
                                )
                                v3.VBtn(
                                    icon="mdi-plus",
                                    click=ctrl.add_hub_repo,
                                    density="compact",
                                    variant="tonal",
                                    color="primary",
                                )
                            # Chip list of registered repos with a remove button.
                            with html.Div(
                                v_if=("(hub_repos || []).length > 0",),
                                classes="mt-1 d-flex flex-wrap",
                            ):
                                v3.VChip(
                                    "{{ repo }}",
                                    v_for="repo in hub_repos",
                                    key="repo",
                                    closable=True,
                                    size="small",
                                    classes="mr-1 mb-1",
                                    click_close=(ctrl.remove_hub_repo, "[repo]"),
                                )
                    with html.Div(v_if=("allow_dataset_change",)):
                        v3.VSelect(
                            label="Dataset",
                            v_model=("dataset_id",),
                            items=(
                                "source_tab === 'hub' ? hub_dataset_ids : local_dataset_ids",
                            ),
                            density="compact",
                            hide_details=True,
                        )

                with html.Div(v_if=("allow_root_change",), classes="mb-1"):
                    v3.VBtn(
                        "Open in ParaView",
                        click=ctrl.open_in_paraview,
                        disabled=("!dataset_id || source_tab !== 'local'",),
                        color="primary",
                        variant="tonal",
                        block=True,
                    )
                    v3.VTooltip(
                        text=(
                            "Open a local dataset in ParaView. Add paraview "
                            "to your PATH, or set PARAVIEW_EXEC to the full "
                            "executable path before starting plaid-viewer. "
                            "Hub datasets are not supported."
                        ),
                        activator="parent",
                    )
                html.Div(
                    "{{ paraview_status }}",
                    v_if=("allow_root_change && paraview_status",),
                    classes="text-caption mb-3",
                )

                with html.Div(classes="rounded-lg border pa-2 mb-3"):
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "Sample to load: Split, globals, base and fields",
                            classes="text-subtitle-2 mb-1",
                        )

                    v3.VSelect(
                        label="Split",
                        v_model=("split",),
                        items=("splits",),
                        density="compact",
                        hide_details=True,
                    )
                    v3.VSwitch(
                        label="Sample Globals",
                        v_model=("show_globals",),
                        density="compact",
                        hide_details=True,
                        color="primary",
                        classes="text-subtitle-1 font-weight-medium py-1",
                        style="flex: 0 0 auto;",
                    )
                    html.Div(
                        "Available Bases",
                        classes="text-subtitle-2 mb-1 mt-2",
                    )
                    # ``mandatory`` is intentionally left off so the user
                    # can deselect every base (clicking the active one a
                    # second time clears the toggle). An empty selection
                    # combined with ``show_globals=False`` makes
                    # ``_apply_user_filter`` push an empty feature filter,
                    # which clears the scene and shows the
                    # "Pick a Base or enable Globals to load the sample"
                    # placeholder.
                    # ``selected-class="bg-primary text-white"`` makes the
                    # active base visually obvious: Vuetify applies it to
                    # the toggled button, which would otherwise only differ
                    # from the inactive ones by a subtle grey background.
                    # ``color="primary"`` covers the case where the global
                    # theme overrides the default ``bg-primary`` token.
                    with v3.VBtnToggle(
                        v_model=("active_base",),
                        density="compact",
                        divided=True,
                        color="primary",
                        selected_class="bg-primary text-white",
                        classes="flex-wrap mb-2",
                    ):
                        v3.VBtn(
                            "{{ base }}",
                            v_for="base in base_options",
                            key="base",
                            value=("base",),
                            size="small",
                            variant=("active_base === base ? 'flat' : 'outlined'",),
                        )

                    # Feature filter panel sits between the Base toggle
                    # and sample navigation / rendering controls.
                    # Streaming datasets need this panel too: selecting a Base
                    # loads only geometry, so without it there is no way to
                    # request arrays for the field-to-plot dropdown. Applying
                    # a new selection restarts the stream at its first record.
                    with html.Div(
                        v_if=("has_features",),
                        classes="mb-2",
                    ):
                        with html.Div(classes="d-flex align-center mb-1"):
                            html.Div(
                                "Pre-select browsable field features",
                                classes="text-subtitle-2 flex-grow-1",
                            )
                            v3.VBtn(
                                "Load all",
                                click=ctrl.select_all_features,
                                size="x-small",
                                color="primary",
                                variant="tonal",
                            )
                        with v3.VExpansionPanels(variant="accordion", multiple=True):
                            with v3.VExpansionPanel():
                                v3.VExpansionPanelTitle(
                                    "Select features ({{ (selected_features"
                                    " || []).length }} / {{ (available_features"
                                    " || []).length }})"
                                )
                                with v3.VExpansionPanelText():
                                    html.Div(
                                        "Empty selection loads no fields.",
                                        classes="text-caption text-medium-emphasis mb-1",
                                    )
                                    with html.Div(classes="d-flex mb-1"):
                                        v3.VBtn(
                                            "Clear",
                                            click="selected_features = []",
                                            size="x-small",
                                            variant="text",
                                            classes="mr-1",
                                        )
                                        v3.VBtn(
                                            "Apply",
                                            click=ctrl.apply_features,
                                            size="x-small",
                                            color="primary",
                                            variant="tonal",
                                        )
                                    with html.Div(
                                        style="max-height: 240px; overflow: auto;",
                                        classes="pa-1",
                                    ):
                                        v3.VCheckbox(
                                            v_for="feat in available_features",
                                            key="feat",
                                            v_model=("selected_features",),
                                            value=("feat",),
                                            label=("feat",),
                                            density="compact",
                                            hide_details=True,
                                            multiple=True,
                                        )
                    html.Div(
                        "Select Sample",
                        classes="text-subtitle-2 mb-1 mt-2",
                    )

                    # Sample picker. Two mutually-exclusive widgets:
                    # - Local datasets expose an integer picker and a
                    #   random-access slider over the sample indices.
                    # - Hub streaming datasets have no ``__len__`` and can
                    #   only be consumed forward, so we expose a "Next"
                    #   button that advances the ``_StreamCursor`` by one
                    #   step via ``ctrl.stream_next``.
                    # Pick the data to load before navigating samples;
                    # rendering controls appear in the next card.
                    # On large datasets one slider pixel spans several
                    # indices, so the number input allows precise navigation.
                    with html.Div(
                        v_if=("!is_streaming",),
                        classes="d-flex align-center",
                    ):
                        v3.VNumberInput(
                            v_model=("sample_index",),
                            min=(0,),
                            max=("sample_max_index",),
                            step=(1,),
                            precision=(0,),
                            control_variant="stacked",
                            density="compact",
                            variant="outlined",
                            hide_details=True,
                            disabled=("sample_count === 0",),
                            style="width: 110px; flex: 0 0 110px;",
                            classes="mr-2",
                        )
                        v3.VSlider(
                            v_model_number=("sample_index",),
                            min=0,
                            max=("sample_max_index",),
                            step=1,
                            thumb_label=True,
                            hide_details=True,
                            disabled=("sample_count === 0",),
                        )
                    with html.Div(
                        v_if=("is_streaming",),
                        classes="d-flex align-center mb-1",
                    ):
                        v3.VBtn(
                            "Next",
                            prepend_icon="mdi-arrow-right",
                            click=ctrl.stream_next,
                            disabled=("stream_exhausted",),
                            color="primary",
                            variant="tonal",
                            density="compact",
                            classes="mr-2",
                        )
                        # Sample counter: for local datasets the slider exposes
                        # all ids up-front; for streaming datasets we report the
                        # step number (the total is unknown until the iterator
                        # is exhausted, at which point "end of stream" appears).
                        html.Div(
                            "{{ is_streaming"
                            " ? ('step ' + (stream_position + 1) + (stream_exhausted"
                            " ? ' (end of stream)' : ' (streaming)'))"
                            " : ((sample_id ?? '-') + ' / ' + sample_count + ' samples') }}",
                            classes="text-caption text-medium-emphasis mb-2",
                        )

                    html.Div(
                        "{{ status }}",
                        classes=(
                            "status === 'Pick a Base or enable Globals to load the sample' "
                            "? 'text-caption mt-2 text-error' : 'text-caption mt-2'",
                        ),
                    )
                # Time axis slider, only shown when the sample actually
                # exposes a time axis (time-dependent samples).
                with html.Div(v_if=("time_count > 1",), classes="mb-2"):
                    html.Div(
                        "Time = {{ current_time }} ({{ time_index + 1 }} / {{ time_count }})",
                        classes="text-caption mt-2",
                    )
                    with html.Div(classes="d-flex align-center mt-2"):
                        v3.VBtn(
                            icon=("playing ? 'mdi-pause' : 'mdi-play'",),
                            click="playing = !playing",
                            density="compact",
                            variant="tonal",
                            classes="mr-2",
                        )
                        v3.VBtn(
                            icon="mdi-stop",
                            click=ctrl.stop_playback,
                            density="compact",
                            variant="tonal",
                            classes="mr-2",
                        )
                        v3.VBtn(
                            icon=("play_loop ? 'mdi-repeat' : 'mdi-repeat-off'",),
                            click="play_loop = !play_loop",
                            density="compact",
                            variant="tonal",
                        )
                        v3.VSlider(
                            v_model_number=("time_index",),
                            min=0,
                            max=("time_count > 0 ? time_count - 1 : 0",),
                            step=1,
                            thumb_label=True,
                            hide_details=True,
                        )

                    # Playback controls: Play/Pause + FPS slider + loop.
                    with html.Div(classes="d-flex align-center mt-2"):
                        html.Div(
                            "Animation speed (fps):{{ String(play_fps).padStart(2, ' ') }}",
                            classes="text-caption mt-1",
                            style="white-space: pre; font-family: monospace;",
                        )
                        v3.VSlider(
                            v_model_number=("play_fps",),
                            min=1,
                            max=30,
                            step=1,
                            hide_details=True,
                            density="compact",
                        )

                with html.Div(
                    classes="rounded-lg border pa-2 mb-3",
                    v_if=("active_base",),
                ):
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "3D Rendering options",
                            classes="text-subtitle-2 mb-1",
                        )
                    v3.VSelect(
                        label="Field to plot",
                        v_model=("field",),
                        items=("field_options",),
                        density="compact",
                        hide_details=True,
                    )
                    v3.VSelect(
                        label="Colormap",
                        v_model=("cmap",),
                        items=("cmaps",),
                        density="compact",
                        hide_details=True,
                    )
                    with html.Div(classes="d-flex ga-2"):
                        v3.VTextField(
                            label="Min",
                            v_model=("color_min",),
                            density="compact",
                            hide_details=True,
                            disabled=("color_min_mode !== 'Fix'",),
                        )
                        v3.VSelect(
                            label="Min mode",
                            v_model=("color_min_mode",),
                            items=("color_range_modes",),
                            density="compact",
                            hide_details=True,
                        )
                    with html.Div(classes="d-flex ga-2"):
                        v3.VTextField(
                            label="Max",
                            v_model=("color_max",),
                            density="compact",
                            hide_details=True,
                            disabled=("color_max_mode !== 'Fix'",),
                        )
                        v3.VSelect(
                            label="Max mode",
                            v_model=("color_max_mode",),
                            items=("color_range_modes",),
                            density="compact",
                            hide_details=True,
                        )
                    html.Div(
                        "{{ color_range_error }}",
                        v_if=("color_range_error",),
                        classes="text-error text-caption",
                    )
                    with html.Div(classes="d-flex ga-2"):
                        v3.VSwitch(
                            label="Show edges",
                            v_model=("show_edges",),
                            density="compact",
                            hide_details=True,
                            color="primary",
                        )
                        v3.VSwitch(
                            label="Iso contour",
                            v_model=("iso_contour",),
                            density="compact",
                            hide_details=True,
                            color="primary",
                        )
                    v3.VBtn("Reset camera", click=ctrl.reset_camera, block=True)

                with html.Div(
                    classes="rounded-lg border pa-2 mb-3",
                    v_if=("(sample_globals || []).length > 0",),
                ):
                    # Show globals loaded for the current sample.
                    with html.Div(
                        classes="d-flex justify-center",
                        style=(
                            "margin: -8px -8px 8px; "
                            "border-radius: 8px 8px 0 0; "
                            "background: rgba(var(--v-theme-on-surface), 0.12);"
                        ),
                    ):
                        html.Div(
                            "Sample Globals Output",
                            classes="text-subtitle-2 mb-1",
                        )

                    # PLAID globals for the current sample (filtered out of
                    # ``IterationValues`` / ``TimeValues`` bookkeeping arrays).
                    with html.Div(
                        v_if=("(sample_globals || []).length > 0",),
                        classes="mt-3",
                    ):
                        with v3.VList(density="compact"):
                            with v3.VListItem(
                                v_for="g in sample_globals", key="g.name"
                            ):
                                v3.VListItemTitle(
                                    "{{ g.name }} "
                                    "<span class='text-caption text-medium-emphasis'>"
                                    "({{ g.dtype }}, shape={{ g.shape }})"
                                    "</span>"
                                )
                                v3.VListItemSubtitle(
                                    "{{ g.preview }}", classes="text-caption"
                                )

        # File-system browser dialog for the datasets root. Scoped to the
        # server's ``browse_roots`` sandbox so the user can only reach
        # directories explicitly allowed by the operator.
        with v3.VDialog(v_model=("browse_dialog",), max_width="640"):
            with v3.VCard():
                v3.VCardTitle("Select datasets root")
                v3.VCardSubtitle(
                    "{{ browse_cwd }}", classes="text-caption text-medium-emphasis"
                )
                with v3.VCardText(style="max-height: 50vh; overflow: auto;"):
                    with v3.VList(density="compact"):
                        v3.VListItem(
                            prepend_icon="mdi-arrow-up",
                            title="..",
                            click=ctrl.browse_up,
                            v_if=("browse_parent",),
                        )
                        with v3.VListItem(
                            v_for="e in browse_entries",
                            key="e.path",
                            click=(ctrl.browse_cd, "[e.path]"),
                        ):
                            v3.VListItemTitle("{{ e.name }}")
                            v3.VListItemSubtitle(
                                "PLAID dataset",
                                v_if=("e.is_plaid_candidate",),
                                classes="text-success",
                            )
                with v3.VCardActions():
                    v3.VSpacer()
                    v3.VBtn(
                        "Cancel",
                        click="browse_dialog = false",
                        variant="text",
                    )
                    v3.VBtn(
                        "Use this directory",
                        click=ctrl.browse_select,
                        color="primary",
                        variant="tonal",
                    )

        # Indeterminate progress bar shown under the app bar while a sample
        # or time step is being loaded on the server.
        with layout.toolbar:
            # Small chip in the toolbar that advertises whether the
            # current dataset is streamed from the Hugging Face Hub (the
            # sample slider is then forward-only) or browsed from a
            # local PLAID directory (random access).
            v3.VChip(
                "streaming",
                v_if=("is_streaming",),
                size="small",
                color="secondary",
                prepend_icon="mdi-cloud-download",
                classes="mr-2",
            )
            v3.VProgressLinear(
                indeterminate=True,
                absolute=True,
                location="bottom",
                color="primary",
                v_if=("loading",),
            )

        with layout.content:
            # VContainer.fill-height is a row-oriented flex container in
            # Vuetify: tabs and panels become narrow columns beside each
            # other. Stack them vertically and give the view an explicit
            # height so the remote VTK canvas can measure its parent.
            with html.Div(
                style=(
                    "width: 100%; height: calc(100vh - var(--v-layout-top) "
                    "- var(--v-layout-bottom)); min-width: 0; min-height: 0; "
                    "display: flex; flex-direction: column;"
                ),
            ):
                with v3.VTabs(
                    v_model=("viewer_tab",),
                    color="primary",
                    style="flex: 0 0 auto; width: 100%;",
                ):
                    v3.VTab("Sample 3D View", value="sample")
                    v3.VTab("Dataset Globals", value="globals")
                with html.Div(
                    v_show="viewer_tab === 'sample'",
                    style="flex: 1 1 auto; min-height: 0; width: 100%;",
                ):
                    view = vtk_widgets.VtkRemoteView(
                        pipeline.render_window,
                        ref="view",
                        style="display: block; width: 100%; height: 100%;",
                    )
                    ctrl.view_update = view.update
                    ctrl.view_reset_camera = view.reset_camera
                with html.Div(
                    v_show="viewer_tab === 'globals'",
                    style=(
                        "flex: 1 1 auto; min-height: 0; width: 100%; overflow: hidden;"
                    ),
                ):
                    # The drawer reduces the usable content width without
                    # changing Vuetify's viewport breakpoint. Wrap based on
                    # the actual panel width instead of using md/lg columns.
                    with html.Div(
                        style=(
                            "display: flex; flex-wrap: nowrap; gap: 12px; padding: 12px; "
                            "height: 100%; min-height: 0; box-sizing: border-box;"
                        ),
                    ):
                        with html.Div(
                            style=(
                                "flex: 1 1 400px; max-width: 420px; min-width: 0; "
                                "height: 100%; overflow-y: auto;"
                            ),
                        ):
                            with html.Div(classes="rounded-lg border pa-2 mb-3"):
                                html.Div(
                                    "Data Extraction",
                                    classes="text-subtitle-1 text-center font-weight-medium py-1",
                                    style=(
                                        "margin: -8px -8px 8px; "
                                        "border-radius: 8px 8px 0 0; "
                                        "background: rgba(var(--v-theme-on-surface), 0.12);"
                                    ),
                                )
                                v3.VSelect(
                                    label="Time step Globals",
                                    v_model=("explore_time_step",),
                                    items=(
                                        "[{ title: 'First Time Step Globals', value: 'first' }, "
                                        "{ title: 'Last Time Step Globals', value: 'last' }]",
                                    ),
                                    density="compact",
                                    hide_details=True,
                                    disabled=("is_streaming || !dataset_id",),
                                )
                                v3.VBtn(
                                    "Extract Globals",
                                    click=ctrl.extract_globals,
                                    color="primary",
                                    block=True,
                                    loading=("explore_extracting",),
                                    disabled=(
                                        "is_streaming || !dataset_id || explore_extracting",
                                    ),
                                )
                                html.Div(
                                    "{{ explore_status }}",
                                    classes="text-caption my-2",
                                )
                                with html.A(
                                    href=("explore_csv_url",),
                                    download="plaid_globals.csv",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Download all Globals (CSV)",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                        disabled=("!explore_csv_url",),
                                    )
                                # Shared selection: parallel axes, X/Y/Z choices,
                                # the skrub report and the selected-columns CSV.
                                with html.Div(
                                    "Selected Globals ({{ explore_selected_globals.length }}"
                                    " / {{ explore_names.length }})",
                                    classes="text-subtitle-2 mt-3 mb-1",
                                ):
                                    v3.VTooltip(
                                        text=(
                                            "No Global selected: filter, then click Check "
                                            "(an empty filter checks them all). The "
                                            "selection drives parallel axes, X/Y/Z "
                                            "choices, the selected-Globals CSV and skrub."
                                        ),
                                        activator="parent",
                                        disabled=(
                                            "!explore_names.length || "
                                            "explore_selected_globals.length",
                                        ),
                                    )
                                v3.VTextField(
                                    label="Filter Globals (regular expression)",
                                    v_model=("explore_global_filter",),
                                    density="compact",
                                    hide_details=("!explore_global_filter_error",),
                                    error_messages=("explore_global_filter_error",),
                                    clearable=True,
                                )
                                with html.Div(classes="d-flex mb-2"):
                                    with html.Div(
                                        style="width: 50%; padding: 0 4px; box-sizing: border-box;",
                                    ):
                                        v3.VBtn(
                                            "Check",
                                            click=ctrl.check_filtered_globals,
                                            color="primary",
                                            block=True,
                                            disabled=(
                                                "!explore_filtered_names.length",
                                            ),
                                        )
                                    with html.Div(
                                        style="width: 50%; padding: 0 4px; box-sizing: border-box;",
                                    ):
                                        v3.VBtn(
                                            "Uncheck",
                                            click=ctrl.uncheck_filtered_globals,
                                            color="primary",
                                            block=True,
                                            disabled=(
                                                "!explore_filtered_names.length",
                                            ),
                                        )
                                # Vector Globals expand to thousands of
                                # components: only render the visible rows.
                                with v3.VVirtualScroll(
                                    items=("explore_filtered_names",),
                                    max_height=240,
                                    item_height=32,
                                ):
                                    with html.Template(
                                        raw_attrs=['#default="{ item }"']
                                    ):
                                        v3.VCheckboxBtn(
                                            label=("item",),
                                            value=("item",),
                                            v_model=("explore_selected_globals",),
                                            multiple=True,
                                            density="compact",
                                        )
                            with html.Div(classes="rounded-lg border pa-2 mb-3"):
                                html.Div(
                                    "Export & Report",
                                    classes="text-subtitle-1 text-center font-weight-medium py-1",
                                    style=(
                                        "margin: -8px -8px 8px; "
                                        "border-radius: 8px 8px 0 0; "
                                        "background: rgba(var(--v-theme-on-surface), 0.12);"
                                    ),
                                )
                                with html.A(
                                    href=("explore_columns_csv_url",),
                                    download="plaid_globals_columns.csv",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Download selected Globals (CSV)",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                        disabled=("!explore_columns_csv_url",),
                                    )
                                # Choose between a global report and stacked
                                # per-split reports before generating it.
                                v3.VSwitch(
                                    label="Compare individual splits",
                                    v_model=("explore_compare_splits",),
                                    density="compact",
                                    hide_details=True,
                                    color="primary",
                                    classes="mt-2",
                                    disabled=("splits.length < 2",),
                                )
                                # skrub analyses every column: generate the report
                                # of the selected Globals only on request.
                                v3.VBtn(
                                    "Generate skrub report",
                                    v_if=("!explore_report_url",),
                                    click=ctrl.generate_globals_report,
                                    block=True,
                                    color="primary",
                                    classes="mt-2",
                                    loading=("explore_report_running",),
                                    disabled=(
                                        "!explore_csv_url || explore_report_running "
                                        "|| !explore_selected_globals.length "
                                        "|| !!explore_report_blocker",
                                    ),
                                )
                                html.Div(
                                    "{{ explore_report_blocker }}",
                                    v_if=(
                                        "explore_report_blocker && !explore_report_url",
                                    ),
                                    classes="text-caption text-warning mt-1",
                                )

                                with html.A(
                                    v_if=("explore_report_url",),
                                    href=("explore_report_url",),
                                    target="_blank",
                                    rel="noopener noreferrer",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Open skrub report",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                    )

                                html.Div(
                                    "{{ explore_report_error }}",
                                    v_if=("explore_report_error",),
                                    classes="text-caption text-error mb-2",
                                )
                            with html.Div(classes="rounded-lg border pa-2 mb-3"):
                                html.Div(
                                    "Plot",
                                    classes="text-subtitle-1 text-center font-weight-medium py-1",
                                    style=(
                                        "margin: -8px -8px 8px; "
                                        "border-radius: 8px 8px 0 0; "
                                        "background: rgba(var(--v-theme-on-surface), 0.12);"
                                    ),
                                )
                                html.Div(
                                    "Globals exploration is unavailable for streaming datasets.",
                                    v_if=("is_streaming",),
                                    classes="text-caption mt-2",
                                )
                                html.Div("Splits", classes="text-subtitle-2")
                                with html.Div(v_for="name in splits", key="name"):
                                    v3.VCheckboxBtn(
                                        label=("name",),
                                        value=("name",),
                                        v_model=("explore_splits",),
                                        multiple=True,
                                        density="compact",
                                        disabled=(
                                            "is_streaming || !explore_names.length",
                                        ),
                                    )
                                v3.VSelect(
                                    label="Plot type",
                                    v_model=("explore_plot",),
                                    items=("['1D', '2D', '3D', 'parallel']",),
                                    density="compact",
                                    hide_details=True,
                                    classes="mt-3",
                                )
                                with html.Div(v_if=("explore_plot === 'parallel'",)):
                                    v3.VSelect(
                                        label="Parallel renderer",
                                        v_model=("explore_parallel_mode",),
                                        items=("['lines', 'parcoords']",),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(v_if=("explore_plot !== 'parallel'",)):
                                    v3.VSelect(
                                        label="X",
                                        v_model=("explore_x",),
                                        items=(
                                            "explore_selected_globals.length "
                                            "? explore_selected_globals : explore_names",
                                        ),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(
                                    v_if=(
                                        "explore_plot === '2D' || explore_plot === '3D'",
                                    )
                                ):
                                    v3.VSelect(
                                        label="Y",
                                        v_model=("explore_y",),
                                        items=(
                                            "explore_selected_globals.length "
                                            "? explore_selected_globals : explore_names",
                                        ),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(v_if=("explore_plot === '3D'",)):
                                    v3.VSelect(
                                        label="Z",
                                        v_model=("explore_z",),
                                        items=(
                                            "explore_selected_globals.length "
                                            "? explore_selected_globals : explore_names",
                                        ),
                                        density="compact",
                                        hide_details=True,
                                    )
                                with html.Div(v_if=("explore_plot !== 'parallel'",)):
                                    with html.Div(classes="d-flex align-center"):
                                        with html.Div(
                                            classes="mr-2",
                                            style="display: inline-flex; flex: 0 0 auto;",
                                        ):
                                            v3.VCheckboxBtn(
                                                v_model=("explore_labels",),
                                                label=(
                                                    "explore_labels ? '' : 'Label points'",
                                                ),
                                                density="compact",
                                                raw_attrs=['aria-label="Label points"'],
                                            )
                                            v3.VTooltip(
                                                text=(
                                                    "Adding labels to more than 1,000 "
                                                    "rows can be slow."
                                                ),
                                                activator="parent",
                                            )
                                        with html.Div(
                                            v_if=("explore_labels",),
                                            style="flex: 1 1 auto; min-width: 0;",
                                        ):
                                            v3.VSelect(
                                                label="Label from",
                                                v_model=("explore_label",),
                                                items=("explore_filtered_label_names",),
                                                density="compact",
                                                hide_details=True,
                                            )
                                # Always shown: every configuration change clears
                                # the figure until the user draws it again.
                                v3.VBtn(
                                    "Draw plot",
                                    click=ctrl.draw_globals_plot,
                                    color="primary",
                                    block=True,
                                    classes="mt-2",
                                    disabled=(
                                        "!explore_names.length || explore_plot_requested",
                                    ),
                                )
                                html.Div(
                                    "{{ explore_plot_message }}",
                                    v_if=("explore_plot_message",),
                                    classes="text-caption text-warning mt-1",
                                )

                                with html.A(
                                    href=("explore_selected_csv_url",),
                                    download="plaid_globals_samples.csv",
                                    style="display: block;",
                                ):
                                    v3.VBtn(
                                        "Download selected samples (CSV)",
                                        block=True,
                                        color="primary",
                                        classes="mt-2",
                                        disabled=(
                                            "!explore_has_selection || "
                                            "(explore_plot !== '1D' && "
                                            "explore_plot !== '2D' && "
                                            "(explore_plot !== 'parallel' || "
                                            "explore_parallel_mode !== 'parcoords'))",
                                        ),
                                    )
                                with html.Div(classes="d-flex align-center mt-3"):
                                    html.Div(
                                        "Selected rows ({{ explore_selected_count }})",
                                        classes="text-subtitle-2",
                                    )
                                    v3.VSpacer()
                                    v3.VBtn(
                                        icon="mdi-content-copy",
                                        v_if=("explore_has_selection",),
                                        click=(
                                            # Vue templates only expose ``window``,
                                            # not the ``navigator`` global.
                                            "window.navigator.clipboard"
                                            ".writeText(explore_selected_yaml)"
                                        ),
                                        title="Copy as problem definition split",
                                        density="compact",
                                        variant="text",
                                        size="small",
                                    )
                                html.Div(
                                    "No rows selected.",
                                    v_if=("!explore_has_selection",),
                                    classes="text-caption text-medium-emphasis",
                                )
                                # Indented YAML block, pasteable under
                                # ``train_split:`` / ``test_split:``.
                                html.Pre(
                                    "{{ explore_selected_yaml }}",
                                    v_if=("explore_has_selection",),
                                    classes="text-body-2",
                                    style=(
                                        "max-height: 160px; overflow-y: auto; "
                                        "font-family: monospace; user-select: text;"
                                    ),
                                )
                        with html.Div(
                            style=(
                                "flex: 1 1 300px; min-width: 0; min-height: 0; "
                                "height: 100%;"
                            ),
                        ):
                            with html.Div(
                                v_show="explore_has_plot",
                                style=(
                                    "width: 100%; height: 100%; min-height: 0; "
                                    "display: flex; flex-direction: column;"
                                ),
                            ):
                                explore_figure = plotly_widgets.Figure(
                                    display_logo=False,
                                    restyle=(ctrl.parcoords_restyle, "[$event]"),
                                    selected=(
                                        ctrl.scatter_selected,
                                        "[$event && $event.points ? "
                                        "$event.points.map(p => ({curveNumber: "
                                        "p.curveNumber, pointNumber: p.pointNumber})) "
                                        ": []]",
                                    ),
                                    deselect=ctrl.scatter_deselect,
                                    click=(
                                        ctrl.scatter_click,
                                        "[$event && $event.points ? "
                                        "$event.points.map(p => ({curveNumber: "
                                        "p.curveNumber, pointNumber: p.pointNumber})) "
                                        ": []]",
                                    ),
                                    responsive=True,
                                    autosize=True,
                                    style="width: 100%; height: 100%; flex: 1 1 auto;",
                                )

    # Trigger initial population.
    _refresh_available_features()
    _refresh_splits()

    return server
