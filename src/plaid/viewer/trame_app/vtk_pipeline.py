"""VTK side of the viewer: stderr/log routing, CGNS readers and rendering."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_COLORMAPS = ["viridis", "plasma", "inferno", "magma", "coolwarm", "turbo", "jet"]
CONTINUOUS_COLORS = 256
ISO_CONTOUR_LEVELS = 9
_DEFAULT_SCALAR_BAR_LABELS = 5

_INSTALLED: set[str] = set()  # redirections already installed in this process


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
    if "c_stderr" in _INSTALLED:
        return
    import sys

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
    _INSTALLED.add("c_stderr")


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
    if "vtk_log_router" in _INSTALLED:
        return
    try:
        import vtk
    except ImportError:
        return

    # ``vtkPythonStdStreamCaptureHelper`` is not available in every VTK wheel,
    # so we subclass ``vtkOutputWindow`` in Python and forward all messages.
    class _LoggingOutputWindow(vtk.vtkOutputWindow):  # type: ignore[misc]
        def DisplayText(self, text: str) -> None:
            logger.debug("vtk: %s", text.rstrip())

        def DisplayErrorText(self, text: str) -> None:
            logger.debug("vtk error: %s", text.rstrip())

        def DisplayWarningText(self, text: str) -> None:
            logger.debug("vtk warning: %s", text.rstrip())

        def DisplayGenericWarningText(self, text: str) -> None:
            logger.debug("vtk warning: %s", text.rstrip())

        def DisplayDebugText(self, text: str) -> None:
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
    _INSTALLED.add("vtk_log_router")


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
    import vtk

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
            # Arrays that the previous times did not have start disabled.
            cgns = _cgns_reader_of(reader)
            selections = (
                cgns.GetPointDataArraySelection(),
                cgns.GetCellDataArraySelection(),
            )
            if any(
                selection.GetNumberOfArraysEnabled() < selection.GetNumberOfArrays()
                for selection in selections
            ):
                for selection in selections:
                    selection.EnableAllArrays()
                reader.Modified()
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
) -> tuple[float, float] | None:
    """Return the (min, max) range of ``field_name`` across ``dataset``.

    ``None`` means that the field is absent or has only NaN values.
    """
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
        r = arr.GetRange(component)
        lo = min(lo, r[0])
        hi = max(hi, r[1])

    _visit(dataset)
    # The range of an array full of NaN is inverted.
    return (lo, hi) if lo <= hi else None


def _resolve_color_limit(
    mode: str,
    field_value: float,
    displayed: Any,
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


def _scalar_bar_label_format(lo: float, hi: float, labels: int) -> str:
    """Return a label format with enough digits to tell the labels apart.

    Args:
        lo: Lowest label.
        hi: Highest label.
        labels: Number of evenly spaced labels.

    Returns:
        The default format of VTK, with more than 3 significant digits if needed.
    """
    digits = 3
    step = (hi - lo) / (labels - 1)
    if 0 < step < math.inf:
        largest = max(abs(lo), abs(hi))
        digits = max(digits, math.floor(math.log10(largest / step)) + 2)
    return f"{{:<#6.{digits}g}}"


def _show_scalar_bar_for_field(
    scalar_bar, lut, field_name: str, association: str, iso_contour: bool = False
) -> None:
    """Display ``scalar_bar`` as the legend for the active coloured field."""
    scalar_bar.SetLookupTable(lut)
    scalar_bar.SetTitle(f"{field_name} ({association})")
    # One label per band boundary, so each value marks a colour change.
    labels = ISO_CONTOUR_LEVELS + 1 if iso_contour else _DEFAULT_SCALAR_BAR_LABELS
    scalar_bar.SetNumberOfLabels(labels)
    lo, hi = lut.GetTableRange()
    scalar_bar.SetLabelFormat(_scalar_bar_label_format(lo, hi, labels))
    scalar_bar.SetVisibility(True)


def _update_view(server: Any, ctrl: Any) -> None:
    """Push the current VTK frame once the trame protocol is ready.

    ``build_server`` populates the initial state before ``Server.start`` creates
    the wslink protocol. Trame 4 raises ``ValueError`` when a remote-view update
    is requested during that window, whereas the view already schedules its own
    update on ``on_server_ready``.
    """
    if server.protocol:
        ctrl.view_update()


def _hide_scalar_bar(scalar_bar) -> None:
    """Hide ``scalar_bar`` when no scalar field is currently coloured."""
    scalar_bar.SetVisibility(False)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class _VtkPipeline:  # pragma: no cover - requires real VTK rendering/display stack
    """Minimal reader -> (cut) -> (threshold) -> geometry -> actor pipeline."""

    def __init__(self) -> None:
        import vtk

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
        # Datasets root, dataset and base that the camera was last framed on.
        self.camera_base: tuple[object, object, object] | None = None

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
        import vtk

        pipeline_output = self.reader.GetOutputPort()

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
        # The camera stays in place: without this, a deeper mesh would be cut.
        self.renderer.ResetCameraClippingRange()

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


def _build_lut(cmap: str, lo: float, hi: float, n_colors: int = CONTINUOUS_COLORS):
    """Build a ``vtkLookupTable`` sampling a matplotlib colormap.

    A small ``n_colors`` splits the range into equal bands of solid colour.
    Unknown names fall back to a blue-to-red hue ramp.
    """
    import vtk

    lut = vtk.vtkLookupTable()
    lut.SetTableRange(lo, hi)
    lut.SetNumberOfColors(n_colors)
    if cmap not in _COLORMAPS:
        lut.SetHueRange(0.667, 0.0)
        lut.Build()
        return lut
    import matplotlib

    colormap = matplotlib.colormaps[cmap].resampled(n_colors)
    lut.Build()
    for index in range(n_colors):
        lut.SetTableValue(index, *colormap(index))
    return lut
