"""Helpers of the "Dataset Globals" panel: filters, reports, CSV and selections."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any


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
