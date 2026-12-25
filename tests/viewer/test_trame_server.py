"""Smoke tests for the trame dataset viewer server."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import threading
import types
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from plaid import Sample


@pytest.fixture
def headless_trame_view(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid creating a native VTK interactor in UI/state-only tests.

    Args:
        monkeypatch: Pytest fixture for replacing rendering components.
    """
    from trame.widgets import html, vtk

    from plaid.viewer.trame_app import server as server_module

    class HeadlessPipeline:
        """Provide only the empty-scene operations used by state callbacks."""

        def __init__(self) -> None:
            self.render_window = None
            self.reader = None
            self.mapper = types.SimpleNamespace(
                RemoveAllInputConnections=lambda _port: None,
                ScalarVisibilityOff=lambda: None,
            )
            self.scalar_bar = types.SimpleNamespace(SetVisibility=lambda _value: None)

    class HeadlessRemoteView(html.Div):
        """Keep the trame UI tree without registering a VTK render window."""

        def __init__(self, _render_window: object, **kwargs: object) -> None:
            super().__init__(**kwargs)

        def update(self) -> None:
            """No frame is needed for state-only tests."""

        def reset_camera(self) -> None:
            """No camera is needed for state-only tests."""

    monkeypatch.setattr(server_module, "_VtkPipeline", HeadlessPipeline)
    monkeypatch.setattr(vtk, "VtkRemoteView", HeadlessRemoteView)


class _FakeCGNSReader:
    def __init__(self) -> None:
        self.file_name: str | None = None
        self.enable_calls: list[str] = []

    def SetFileName(self, name: str) -> None:
        self.file_name = name

    def UpdateInformation(self) -> None:
        self.enable_calls.append("UpdateInformation")

    def EnableAllBases(self) -> None:
        self.enable_calls.append("EnableAllBases")

    def EnableAllPointArrays(self) -> None:
        self.enable_calls.append("EnableAllPointArrays")

    def EnableAllCellArrays(self) -> None:
        self.enable_calls.append("EnableAllCellArrays")


class _FakeCGNSFileSeriesReader:
    def __init__(self) -> None:
        self.inner: _FakeCGNSReader | None = None
        self.file_names: list[str] = []
        self.update_information_calls = 0

    def SetReader(self, inner) -> None:
        self.inner = inner

    def AddFileName(self, name: str) -> None:
        self.file_names.append(name)

    def UpdateInformation(self) -> None:
        self.update_information_calls += 1


def test_pipeline_load_keeps_camera_until_explicit_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacing a reader must not move the server-side camera."""
    import vtk

    from plaid.viewer.trame_app import server as server_module
    from plaid.viewer.trame_app import vtk_pipeline

    pipeline = server_module._VtkPipeline.__new__(server_module._VtkPipeline)
    pipeline.renderer = vtk.vtkRenderer()
    camera = pipeline.renderer.GetActiveCamera()
    camera.SetPosition(4, 5, 6)
    camera.SetFocalPoint(1, 2, 3)
    camera.SetViewUp(0, 0, 1)
    camera.SetParallelScale(7)
    monkeypatch.setattr(vtk_pipeline, "_load_reader", lambda _path: object())

    pipeline.load(tmp_path / "first.cgns")
    pipeline.load(tmp_path / "second.cgns")
    assert camera.GetPosition() == (4, 5, 6)
    assert camera.GetFocalPoint() == (1, 2, 3)
    assert camera.GetViewUp() == (0, 0, 1)
    assert camera.GetParallelScale() == 7

    pipeline.reset_camera()
    assert camera.GetPosition() != (4, 5, 6)


@pytest.mark.usefixtures("headless_trame_view")
@pytest.mark.parametrize(
    ("next_times", "expected_index", "expected_time"),
    [
        ([0.0, 2.0, 4.0], 1, 2.0),
        ([0.0, 2.5, 5.0], 1, 2.5),
        ([0.0, 1.0], 1, 1.0),
        ([], 0, None),
    ],
)
def test_sample_change_preserves_closest_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    next_times: list[float],
    expected_index: int,
    expected_time: float | None,
) -> None:
    """Changing samples keeps the physical time when possible."""
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services.paraview_artifact_service import (
        ParaviewArtifactService,
    )
    from plaid.viewer.services.plaid_dataset_service import (
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app import server as server_module
    from plaid.viewer.trame_app import time_axis
    from plaid.viewer.trame_app.server import build_server

    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name=f"time-{next_times}", **kwargs),
    )

    class Reader:
        """Represent a loaded mesh in the headless test."""

        def Update(self) -> None:
            """Accept an update to the current step."""

        def GetOutput(self) -> None:
            """Return an empty mesh."""

    class Pipeline:
        """Count the camera resets across sample loads."""

        def __init__(self) -> None:
            self.render_window = None
            self.reader = None
            self.camera_base = None
            self.mapper = types.SimpleNamespace(
                RemoveAllInputConnections=lambda _port: None,
                ScalarVisibilityOff=lambda: None,
            )
            self.scalar_bar = types.SimpleNamespace(SetVisibility=lambda _value: None)
            self.reset_count = 0

        def load(self, _path: Path) -> None:
            """Replace the reader but retain camera state."""
            self.reader = Reader()

        def update(self, **_kwargs: object) -> None:
            """Accept a pipeline update."""

        def reset_camera(self) -> None:
            """Record explicit or initial camera resets."""
            self.reset_count += 1

    pipeline = Pipeline()
    reader_times: list[float] = []
    monkeypatch.setattr(server_module, "_VtkPipeline", lambda: pipeline)
    monkeypatch.setattr(
        server_module, "_reader_bases_and_fields", lambda _reader: ([], [], [])
    )
    monkeypatch.setattr(server_module, "_apply_base_selection", lambda *_args: None)
    for module in (server_module, time_axis):
        monkeypatch.setattr(
            module,
            "_advance_reader_time",
            lambda _reader, time: reader_times.append(time),
        )

    class TimedService(PlaidDatasetService):
        """Expose distinct time axes for local samples."""

        def get_features(self, dataset_id: str) -> list[str]:  # noqa: ARG002
            """Keep a mesh feature enabled while navigating samples."""
            return ["Base_2_3"]

        def list_time_values(self, ref) -> list[float]:
            """Return the time axis for the selected sample."""
            return [0.0, 2.0, 4.0] if ref.sample_id == "0" else next_times

    source = Path(__file__).resolve().parents[1] / "containers" / "dataset_cgns"
    root, other_root = tmp_path / "root", tmp_path / "other"
    for copy in (root / "a", root / "dataset_cgns", other_root / "a"):
        shutil.copytree(source, copy)
    service = TimedService(ViewerConfig(datasets_root=root, browse_roots=(tmp_path,)))
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    server.state.ready()
    server.state.active_base = "Base_2_3"
    server.state.flush()
    assert server.state.status.startswith("Loaded sample")
    server.state.time_index = 1
    server.state.flush()
    assert server.state.current_time == 2.0

    server.state.sample_index = 1
    server.state.flush()
    assert server.state.sample_id == "1"
    assert pipeline.reset_count == 1
    assert server.state.time_values == next_times
    assert server.state.time_index == expected_index
    assert server.state.current_time == expected_time
    if expected_time is not None:
        assert reader_times[-1] == expected_time

    def reset_count_after_load(change: Callable[[], None]) -> int:
        """Apply ``change``, pick a base and return the number of resets."""
        change()
        server.state.flush()
        server.state.active_base = "Base_2_3"
        server.state.flush()
        assert server.state.status.startswith("Loaded sample")
        return pipeline.reset_count

    def select(dataset_id: str) -> None:
        server.state.dataset_id = dataset_id

    def change_root() -> None:
        server.state.datasets_root_text = str(other_root)
        server.controller.apply_datasets_root()

    # Another dataset can have another size: the camera must frame it again,
    # also when a new root has a dataset of the same name.
    first = server.state.dataset_id
    assert reset_count_after_load(lambda: select("dataset_cgns")) == 2
    assert reset_count_after_load(lambda: select(first)) == 3
    assert reset_count_after_load(change_root) == 4
    assert server.state.dataset_id == first


def test_pipeline_update_keeps_the_whole_mesh_in_view() -> None:
    """A deeper mesh is not cut when the camera stays in place."""
    import vtk

    from plaid.viewer.trame_app import server as server_module

    pipeline = server_module._VtkPipeline.__new__(server_module._VtkPipeline)
    pipeline.renderer = vtk.vtkRenderer()
    pipeline.mapper = vtk.vtkCompositePolyDataMapper()
    pipeline.actor = vtk.vtkActor()
    pipeline.actor.SetMapper(pipeline.mapper)
    pipeline.renderer.AddActor(pipeline.actor)
    pipeline.scalar_bar = vtk.vtkScalarBarActor()

    def show(depth: float) -> None:
        """Show a box of the given depth, from ``z = 0`` towards the camera."""
        box = vtk.vtkCubeSource()
        box.SetBounds(0, 1, 0, 1, 0, depth)
        box.Update()
        blocks = vtk.vtkMultiBlockDataSet()
        blocks.SetBlock(0, box.GetOutput())
        pipeline.reader = vtk.vtkTrivialProducer()
        pipeline.reader.SetOutput(blocks)
        pipeline.update(
            field=None,
            association="point",
            cmap="viridis",
            show_edges=False,
            color_range=(0.0, 1.0),
        )

    show(0.0)
    pipeline.reset_camera()
    camera = pipeline.renderer.GetActiveCamera()
    position = camera.GetPosition()
    show(1.0)
    assert camera.GetPosition() == position
    near, far = camera.GetClippingRange()
    assert near <= position[2] - 1.0
    assert far >= position[2]


@pytest.mark.parametrize("allow_root_change", [True, False])
@pytest.mark.usefixtures("headless_trame_view")
def test_dataset_selector_is_independent_of_root_controls(
    tmp_path: Path,
    allow_root_change: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hide desktop controls for pinned roots, but keep dataset selection.

    Args:
        tmp_path: Temporary datasets root and artifact directory.
        allow_root_change: Whether desktop root controls are enabled.
        monkeypatch: Pytest fixture for isolating the trame server name.
    """
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services.paraview_artifact_service import (
        ParaviewArtifactService,
    )
    from plaid.viewer.services.plaid_dataset_service import (
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(
            name=f"dataset-selector-{allow_root_change}", **kwargs
        ),
    )

    class DatasetSelectorParser(HTMLParser):
        """Record visibility conditions surrounding the dataset selector."""

        def __init__(self) -> None:
            super().__init__()
            self.conditions: list[str] = []
            self.selector_conditions: list[str] | None = None
            self.root_conditions: list[str] | None = None
            self.paraview_conditions: list[str] | None = None
            self.tooltip_conditions: list[str] | None = None
            self.status_conditions: list[str] | None = None

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            """Track open div conditions and inspect the dataset selector."""
            attributes = dict(attrs)
            if tag == "div":
                self.conditions.append(attributes.get("v-if", ""))
            if tag == "vselect" and attributes.get("label") == "Dataset":
                self.selector_conditions = list(self.conditions)
            if tag == "vtextfield" and attributes.get("label") == "Datasets root":
                self.root_conditions = list(self.conditions)
            if tag == "vtooltip" and attributes.get("text", "").startswith(
                "Open a local dataset in ParaView."
            ):
                self.tooltip_conditions = list(self.conditions)

        def handle_data(self, data: str) -> None:
            """Record visibility conditions for ParaView controls.

            Args:
                data: Text content from the generated UI template.
            """
            if data.strip() == "Open in ParaView":
                self.paraview_conditions = list(self.conditions)
            if data.strip() == "{{ paraview_status }}":
                self.status_conditions = list(self.conditions)

        def handle_endtag(self, tag: str) -> None:
            """Remove the visibility condition for a closed div."""
            if tag == "div":
                self.conditions.pop()

    service = PlaidDatasetService(
        ViewerConfig(datasets_root=tmp_path, allow_root_change=allow_root_change)
    )
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    server.state.ready()

    parser = DatasetSelectorParser()
    parser.feed(server.state["trame__template_main"])
    assert server.state.allow_root_change is allow_root_change
    assert parser.selector_conditions is not None
    assert "allow_dataset_change" in parser.selector_conditions
    assert "allow_root_change" not in parser.selector_conditions
    # A locked dataset fixes the root too, but can still be opened in ParaView.
    assert parser.root_conditions is not None
    assert "allow_dataset_change" in parser.root_conditions
    assert "allow_root_change" in parser.root_conditions
    assert parser.paraview_conditions is not None
    assert "allow_dataset_change" not in parser.paraview_conditions
    assert "allow_root_change" in parser.paraview_conditions
    assert parser.tooltip_conditions is not None
    assert "allow_root_change" in parser.tooltip_conditions
    assert parser.status_conditions is not None
    assert "allow_root_change && paraview_status" in parser.status_conditions


@pytest.mark.usefixtures("headless_trame_view")
def test_open_in_paraview_uses_current_local_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Launch only the selected local dataset, not another root or Hub repo."""
    from trame import app

    from plaid.viewer import paraview_session
    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import (
        ParaviewArtifactService,
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    monkeypatch.delenv("PARAVIEW_EXEC", raising=False)
    for name in ("first", "second"):
        (tmp_path / name / "data").mkdir(parents=True)
    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name="open-paraview-test", **kwargs),
    )
    launched: list[Path] = []

    def launch(path: Path) -> types.SimpleNamespace:
        """Record the selected path without starting a desktop application."""
        launched.append(path)
        return types.SimpleNamespace(port=8123)

    monkeypatch.setattr(paraview_session, "open_dataset_in_paraview", launch)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset("org/repo")
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    server.state.ready()
    assert "Open in ParaView" in server.state["trame__template_main"]
    assert "Add paraview to your PATH" in server.state["trame__template_main"]
    assert "PARAVIEW_EXEC" in server.state["trame__template_main"]
    assert "Hub datasets are not supported" in server.state["trame__template_main"]

    server.state.dataset_id = "second"
    server.state.flush()
    server.controller.open_in_paraview()
    assert launched == [tmp_path / "second"]
    assert "8123" in server.state.paraview_status

    server.state.dataset_id = "org/repo"
    server.state.flush()
    server.controller.open_in_paraview()
    assert launched == [tmp_path / "second"]
    assert "Select a local dataset" in server.state.paraview_status

    server.state.dataset_id = "first"
    server.state.flush()
    monkeypatch.setattr(
        paraview_session,
        "open_dataset_in_paraview",
        lambda _path: (_ for _ in ()).throw(OSError("not installed")),
    )
    server.controller.open_in_paraview()
    assert "not installed" in server.state.paraview_status

    def missing_executable(_path: Path) -> None:
        """Model the launcher failing to find the ParaView executable."""
        raise FileNotFoundError(2, "No such file or directory", "paraview")

    monkeypatch.setattr(
        paraview_session, "open_dataset_in_paraview", missing_executable
    )
    server.controller.open_in_paraview()
    assert "paraview to your PATH" in server.state.paraview_status
    assert "PARAVIEW_EXEC" in server.state.paraview_status

    monkeypatch.setenv("PARAVIEW_EXEC", "/opt/paraview/bin/paraview")

    def missing_custom_executable(_path: Path) -> None:
        """Model a missing custom ParaView executable."""
        raise FileNotFoundError(
            2, "No such file or directory", "/opt/paraview/bin/paraview"
        )

    monkeypatch.setattr(
        paraview_session, "open_dataset_in_paraview", missing_custom_executable
    )
    server.controller.open_in_paraview()
    assert "PARAVIEW_EXEC" in server.state.paraview_status

    monkeypatch.setattr(
        paraview_session,
        "open_dataset_in_paraview",
        lambda _path: (_ for _ in ()).throw(FileNotFoundError("dataset missing")),
    )
    server.controller.open_in_paraview()
    assert "dataset missing" in server.state.paraview_status
    assert "Add paraview" not in server.state.paraview_status


@pytest.mark.usefixtures("headless_trame_view")
def test_local_sample_picker_has_number_input_before_slider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use native steppers and a numeric maximum for local sample navigation."""
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services.paraview_artifact_service import (
        ParaviewArtifactService,
    )
    from plaid.viewer.services.plaid_dataset_service import (
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    class SamplePickerParser(HTMLParser):
        """Collect the controls inside the local-only sample picker."""

        def __init__(self) -> None:
            super().__init__()
            self.depth = 0
            self.controls: list[tuple[str, dict[str, str | None]]] = []

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            """Record controls nested inside the local picker.

            Args:
                tag: HTML element name.
                attrs: Element attributes.
            """
            attributes = dict(attrs)
            if tag == "div":
                if self.depth:
                    self.depth += 1
                elif attributes.get("v-if") == "!is_streaming":
                    self.depth = 1
            elif self.depth:
                self.controls.append((tag, attributes))

        def handle_endtag(self, tag: str) -> None:
            """Leave the picker when its outer div closes.

            Args:
                tag: HTML element name.
            """
            if tag == "div" and self.depth:
                self.depth -= 1

    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name="sample-picker-layout", **kwargs),
    )
    dataset_root = Path(__file__).resolve().parents[1] / "containers"
    service = PlaidDatasetService(ViewerConfig(datasets_root=dataset_root))
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    server.state.ready()
    parser = SamplePickerParser()
    parser.feed(server.state["trame__template_main"])

    assert [tag for tag, _ in parser.controls] == ["vnumberinput", "vslider"]
    number_input, slider = (attrs for _, attrs in parser.controls)
    # Vuetify parses the number input's text internally. Vue's .number
    # modifier on it turns its intermediate text into a number too early,
    # triggering a `t.replace is not a function` JS error while typing.
    assert number_input["v-model"] == slider["v-model.number"] == "sample_index"
    assert "v-model.number" not in number_input
    # Native increment computes model + step; static HTML step="1" can
    # reach Vuetify as a string and produce "01" instead of 1.
    assert number_input[":min"] == slider["min"] == "0"
    assert number_input[":max"] == slider[":max"] == "sample_max_index"
    assert number_input[":step"] == slider["step"] == "1"
    assert number_input["controlvariant"] == "stacked"
    assert number_input[":precision"] == "0"
    assert number_input[":disabled"] == slider[":disabled"]
    assert server.state.sample_count == 10
    assert server.state.sample_index == 0
    assert server.state.sample_max_index == 9
    assert len(server.state.sample_ids) == 10

    server.state.sample_index = 1
    server.state.flush()
    assert server.state.sample_id == "1"
    assert server.state.sample_max_index == 9
    assert server.state.sample_count == 10

    server.state.sample_index = "5"
    server.state.flush()
    assert server.state.sample_index == 5
    assert server.state.sample_id == "5"

    server.state.sample_index = 20
    server.state.flush()
    assert server.state.sample_index == 9
    assert server.state.sample_id == "9"

    server.state.sample_index = -1
    server.state.flush()
    assert server.state.sample_index == 0
    assert server.state.sample_id == "0"


def test_load_reader_series_uses_vtk_cgns_file_series_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``.cgns.series`` sidecar must drive a ``vtkCGNSFileSeriesReader``.

    This guards against regressing to ``vtkFileSeriesReader``, which is not
    available in the ``vtk`` PyPI wheel and would silently break time-series
    rendering.
    """
    series_path = tmp_path / "meshes.cgns.series"
    sidecar = {
        "file-series-version": "1.0",
        "files": [
            {"name": "meshes/mesh_000000001.cgns", "time": 1.5},
            {"name": "meshes/mesh_000000000.cgns", "time": 0.0},
        ],
    }
    series_path.write_text(json.dumps(sidecar))

    fake_vtk = types.SimpleNamespace(
        vtkCGNSReader=_FakeCGNSReader,
        vtkCGNSFileSeriesReader=_FakeCGNSFileSeriesReader,
    )
    monkeypatch.setitem(sys.modules, "vtk", fake_vtk)

    from plaid.viewer.trame_app.server import _load_reader

    reader = _load_reader(series_path)

    assert isinstance(reader, _FakeCGNSFileSeriesReader)
    assert isinstance(reader.inner, _FakeCGNSReader)
    # File names are added in ascending time order, not sidecar order.
    expected_order = [
        str((tmp_path / "meshes/mesh_000000000.cgns").resolve()),
        str((tmp_path / "meshes/mesh_000000001.cgns").resolve()),
    ]
    assert reader.file_names == expected_order
    assert reader.update_information_calls == 1
    # Inner reader must have had its selections enabled so the pipeline
    # produces non-empty output.
    assert reader.inner.enable_calls == [
        "EnableAllBases",
        "EnableAllPointArrays",
        "EnableAllCellArrays",
    ]


def test_select_initial_dataset_id_prefers_configured_dataset() -> None:
    from plaid.viewer.trame_app.server import (
        _select_initial_dataset_id,
    )

    assert _select_initial_dataset_id("b", ["a", "b"], ["org/repo"]) == "b"
    assert (
        _select_initial_dataset_id("org/repo", ["a", "b"], ["org/repo"]) == "org/repo"
    )


def test_select_initial_dataset_id_falls_back_to_existing_dataset() -> None:
    from plaid.viewer.trame_app.server import (
        _select_initial_dataset_id,
    )

    assert _select_initial_dataset_id("missing", ["a", "b"], ["org/repo"]) == "a"
    assert _select_initial_dataset_id(None, [], ["org/repo"]) == "org/repo"
    assert _select_initial_dataset_id(None, [], []) is None


def test_update_view_skips_push_before_protocol_is_ready() -> None:
    from plaid.viewer.trame_app.server import _update_view

    calls: list[None] = []
    server = types.SimpleNamespace(protocol=None)
    ctrl = types.SimpleNamespace(view_update=lambda: calls.append(None))

    _update_view(server, ctrl)

    assert calls == []


def test_update_view_pushes_frame_when_protocol_is_ready() -> None:
    from plaid.viewer.trame_app.server import _update_view

    calls: list[None] = []
    server = types.SimpleNamespace(protocol=object())
    ctrl = types.SimpleNamespace(view_update=lambda: calls.append(None))

    _update_view(server, ctrl)

    assert calls == [None]


@pytest.mark.usefixtures("headless_trame_view")
def test_color_range_controls_follow_field_and_reject_invalid_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the actual trame callbacks with successive field ranges."""
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import (
        ParaviewArtifactService,
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app import server as module

    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name="color-range-controls", **kwargs),
    )
    field_range = [1.0, 5.0]
    applied: list[tuple[float, float]] = []

    class Reader:
        """Return a distinct field range on successive redraws."""

        def GetOutput(self) -> None:
            """Represent the current reader output."""

    class Pipeline:
        """Record the color range passed to the actual VTK pipeline."""

        def __init__(self) -> None:
            self.reader = None
            self.render_window = None
            self.mapper = types.SimpleNamespace(
                RemoveAllInputConnections=lambda _port: None,
                ScalarVisibilityOff=lambda: None,
            )
            self.scalar_bar = types.SimpleNamespace(SetVisibility=lambda _value: None)

        def update(self, **kwargs: object) -> None:
            """Record the scalar limits selected by the server."""
            applied.append(kwargs["color_range"])

    pipeline = Pipeline()
    monkeypatch.setattr(module, "_VtkPipeline", lambda: pipeline)
    monkeypatch.setattr(module, "_compute_field_range", lambda *_: tuple(field_range))
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    server = module.build_server(service, ParaviewArtifactService(service, tmp_path))
    state = server.state
    state.ready()
    pipeline.reader = Reader()
    state.field = "point:pressure"
    state.flush()
    assert applied[-1] == (1.0, 5.0)
    field_range[:] = [2.0, 4.0]
    state.color_min_mode = "Grow only"
    state.color_max_mode = "Grow only"
    state.flush()
    assert applied[-1] == (1.0, 5.0)
    field_range[:] = [-3.0, 7.0]
    state.cmap = "jet"
    state.flush()
    assert applied[-1] == (-3.0, 7.0)
    state.color_max_mode = "Fix"
    state.color_max = "10"
    state.flush()
    assert applied[-1] == (-3.0, 10.0)
    state.color_min = "oops"  # Disabled in the UI while Grow only.
    state.color_min_mode = "Fix"
    state.flush()
    assert applied[-1] == (-3.0, 10.0)
    assert state.color_range_error
    assert state.color_min == "oops"
    state.color_min = "-5"
    state.flush()
    assert applied[-1] == (-5.0, 10.0)
    assert not state.color_range_error
    state.color_min = "11"
    state.flush()
    assert applied[-1] == (-5.0, 10.0)
    assert "less than" in state.color_range_error
    state.color_min = "-5"
    state.flush()
    state.color_min_mode = "Dynamic"
    field_range[:] = [0.0, 3.0]
    state.flush()
    assert applied[-1] == (0.0, 10.0)
    state.field = "cell:temperature"
    field_range[:] = [1.0, 2.0]
    state.flush()
    assert applied[-1] == (1.0, 10.0)
    # A constant field has equal limits, which is only an error for typed ones.
    state.color_max_mode = "Dynamic"
    state.flush()
    assert applied[-1] == (1.0, 2.0)
    field_range[:] = [4.0, 4.0]
    state.cmap = "viridis"
    state.flush()
    assert applied[-1] == (4.0, 4.0)
    assert not state.color_range_error
    state.color_min_mode = state.color_max_mode = "Grow only"
    state.flush()
    assert applied[-1] == (4.0, 4.0)
    assert not state.color_range_error
    state.color_min = "4"
    state.color_min_mode = "Fix"
    state.flush()
    assert "less than" in state.color_range_error


@pytest.mark.usefixtures("headless_trame_view")
def test_main_panel_does_not_animate_layout_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Avoid a ResizeObserver loop while the footer height is measured."""
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import (
        ParaviewArtifactService,
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name="layout-transition", **kwargs),
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    server.state.ready()
    template = server.state["trame__template_main"]
    assert '<VMain style="transition: none;">' in template


@pytest.mark.usefixtures("headless_trame_view")
def test_color_range_ui_has_independent_limits_and_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expose both editable values and independent mode selectors."""
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import (
        ParaviewArtifactService,
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name="color-range-ui", **kwargs),
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    server.state.ready()
    template = server.state["trame__template_main"]
    for name in ("min", "max"):
        assert f'label="{name.title()}"' in template
        assert f'v-model="color_{name}"' in template
        assert f'v-model="color_{name}_mode"' in template
    assert server.state.color_range_modes == ["Dynamic", "Fix", "Grow only"]


@pytest.mark.usefixtures("headless_trame_view")
def test_iso_contour_switch_reaches_the_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Iso contour switch is shown and redraws the view with 9 bands."""
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import (
        ParaviewArtifactService,
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app import server as module

    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name="iso-contour", **kwargs),
    )
    applied: list[object] = []

    class Reader:
        def GetOutput(self) -> None:
            """Represent the current reader output."""

    class Pipeline:
        """Record the iso-contour flag passed to the VTK pipeline."""

        def __init__(self) -> None:
            self.reader = None
            self.render_window = None
            self.mapper = types.SimpleNamespace(
                RemoveAllInputConnections=lambda _port: None,
                ScalarVisibilityOff=lambda: None,
            )
            self.scalar_bar = types.SimpleNamespace(SetVisibility=lambda _value: None)

        def update(self, **kwargs: object) -> None:
            applied.append(kwargs["iso_contour"])

    pipeline = Pipeline()
    monkeypatch.setattr(module, "_VtkPipeline", lambda: pipeline)
    monkeypatch.setattr(module, "_compute_field_range", lambda *_: (0.0, 1.0))
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    server = module.build_server(service, ParaviewArtifactService(service, tmp_path))
    state = server.state
    state.ready()

    template = state["trame__template_main"]
    assert 'label="Iso contour"' in template
    assert 'v-model="iso_contour"' in template
    assert state.iso_contour is False

    pipeline.reader = Reader()
    state.field = "point:pressure"
    state.flush()
    assert applied[-1] is False
    state.iso_contour = True
    state.flush()
    assert applied[-1] is True
    state.iso_contour = False
    state.flush()
    assert applied[-1] is False


@pytest.mark.usefixtures("headless_trame_view")
def test_streaming_base_options_survive_initialisation_and_split_switch(
    tmp_path: Path,
) -> None:
    """A streamed dataset's metadata bases remain selectable before Next."""
    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.models import DatasetDetail
    from plaid.viewer.services.paraview_artifact_service import (
        ParaviewArtifactService,
    )
    from plaid.viewer.services.plaid_dataset_service import (
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    repo_id = "test/force_asr"
    mesh_path = "Base_2_2/Zone/GridCoordinates/CoordinateX"
    field_path = "Base_2_2/Zone/VertexFields/pressure"

    class StreamingService(PlaidDatasetService):
        """Use real metadata filtering without contacting the Hub."""

        def is_streaming(self, dataset_id: str) -> bool:  # noqa: ARG002
            """Mark the registered repository as a stream."""
            return True

        def _open(self, dataset_id: str) -> tuple[dict, dict]:  # noqa: ARG002
            """Return empty streams without connecting to the Hub."""
            return {"res_SENS": iter(()), "other": iter(())}, {}

        def get_dataset(self, dataset_id: str) -> DatasetDetail:
            """Expose two splits without opening a remote dataset."""
            return DatasetDetail(
                dataset_id=dataset_id,
                is_streaming=True,
                path=f"hf://{dataset_id}",
                splits={"res_SENS": None, "other": None},
            )

        def reset_stream_cursor(self, dataset_id: str, split: str | None) -> None:
            """Avoid fetching Parquet data while resetting an empty stream."""

    service = StreamingService(ViewerConfig())
    service.add_hub_dataset(repo_id)
    service._feature_metadata[repo_id] = (
        ["Base_2_2", "Base_2_2/Zone/ZoneType", mesh_path],
        [field_path],
    )
    artifact_service = ParaviewArtifactService(service, tmp_path)
    server = build_server(service, artifact_service)

    # State callbacks are dispatched only when the trame state becomes ready.
    server.state.ready()
    assert server.state.base_options == ["Base_2_2"]
    assert server.state.sample_id is None
    assert server.state.stream_position == -1
    assert server.state.stream_exhausted is False

    server.state.split = "other"
    server.state.flush()
    assert server.state.base_options == ["Base_2_2"]
    assert server.state.sample_id is None

    server.state.active_base = "Base_2_2"
    server.state.flush()
    assert server.state.base_options == ["Base_2_2"]
    assert mesh_path in service.get_features(repo_id)
    assert field_path in server.state.available_features
    assert field_path not in service.get_features(repo_id)

    # Applying a field after a mesh-only sample was displayed must
    # invalidate the previous step as well as update the feature filter.
    server.state.stream_position = 0
    server.state.sample_id = "cursor"
    server.state.field_options = ["point:old_field"]
    server.state.selected_features = [field_path]
    server.controller.apply_features()
    server.state.flush()

    assert mesh_path in service.get_features(repo_id)
    assert field_path in service.get_features(repo_id)
    assert server.state.stream_position == -1
    assert server.state.sample_id is None
    assert server.state.field_options == []


@pytest.mark.usefixtures("headless_trame_view")
def test_time_step_change_discards_extracted_globals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Switching time step drops stale Globals without re-extracting them."""
    from trame import app

    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services.paraview_artifact_service import (
        ParaviewArtifactService,
    )
    from plaid.viewer.services.plaid_dataset_service import (
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    get_server = app.get_server
    monkeypatch.setattr(
        app, "get_server", lambda **kwargs: get_server(name="time-step", **kwargs)
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    monkeypatch.setattr(
        service,
        "extract_globals",
        lambda *_a, **_k: pytest.fail("extraction must not be automatic"),
    )
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    server.state.ready()

    server.state.explore_names = ["Global/a"]
    server.state.explore_selected_globals = ["Global/a"]
    server.state.explore_csv_url = "csv/all-token"
    server.state.explore_report_url = "report/old.html"
    server.state.explore_compare_splits = True
    server.state.flush()

    server.state.explore_time_step = "first"
    server.state.flush()

    assert server.state.explore_names == []
    assert server.state.explore_selected_globals == []
    assert server.state.explore_csv_url == ""
    assert server.state.explore_report_url == ""
    assert server.state.explore_compare_splits is False
    assert server.state.explore_status == "Click Extract Globals to load all splits."


@pytest.mark.usefixtures("headless_trame_view")
def test_skrub_split_switch_clears_report_and_keeps_global_default(
    tmp_path: Path,
) -> None:
    """Switching report modes invalidates the previous link in either direction.

    Args:
        tmp_path: Temporary directory for the viewer artifact cache.
    """
    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services.paraview_artifact_service import (
        ParaviewArtifactService,
    )
    from plaid.viewer.services.plaid_dataset_service import (
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    server = build_server(service, ParaviewArtifactService(service, tmp_path))
    state = server.state
    state.ready()

    markup = state["trame__template_main"]
    assert state.explore_compare_splits is False
    assert 'label="Compare individual splits"' in markup
    assert 'v-model="explore_compare_splits"' in markup
    assert 'disabled="splits.length < 2"' in markup
    assert 'label="Compare splits"' not in markup
    assert markup.count("Generate skrub report") == 1

    for enabled in (True, False):
        state.explore_report_url = "previous-report.html"
        state.explore_compare_splits = enabled
        state.flush()
        assert state.explore_report_url == ""
        assert state.explore_compare_splits is enabled


def _build_limited_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, **config: object
) -> tuple[object, object]:
    """Build a server over ``a/ds`` and ``a/other``, next to a root ``b/ds``.

    ``ds`` has one sample in root ``a`` and three in root ``b``; every field
    and Global is named after the root and dataset it belongs to.

    Args:
        tmp_path: Parent of both roots and of the artifact cache.
        monkeypatch: Pytest fixture replacing the disk readers.
        name: Isolated trame server name.
        **config: Extra ``ViewerConfig`` fields.

    Returns:
        The trame server and its dataset service.
    """
    from trame import app

    import plaid.storage as storage
    from plaid.storage.common import reader
    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import (
        ParaviewArtifactService,
        PlaidDatasetService,
    )
    from plaid.viewer.trame_app.server import build_server

    for dataset in ("a/ds", "a/other", "b/ds"):
        (tmp_path / dataset / "data").mkdir(parents=True)

    def tag(path: str) -> str:
        return "_".join(Path(path).parts[-2:])

    def open_dataset(path: str) -> tuple[dict, dict]:
        count = 3 if tag(path) == "b_ds" else 1
        return {"train": list(range(count))}, {"train": types.SimpleNamespace()}

    def metadata(path: str) -> tuple[dict, dict, dict, dict]:
        field = f"Base_2_2/Zone/VertexFields/{tag(path)}"
        return {}, {field: None, f"Global/{tag(path)}": None}, {"train": {}}, {}

    monkeypatch.setattr(storage, "init_from_disk", open_dataset)
    monkeypatch.setattr(reader, "load_infos_from_disk", lambda _path: None)
    monkeypatch.setattr(reader, "load_metadata_from_disk", metadata)
    get_server = app.get_server
    monkeypatch.setattr(
        app, "get_server", lambda **kwargs: get_server(name=name, **kwargs)
    )
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=tmp_path / "a", browse_roots=(tmp_path,), **config)
    )
    server = build_server(service, ParaviewArtifactService(service, tmp_path / "cache"))
    server.state.ready()
    return server, service


@pytest.mark.usefixtures("headless_trame_view")
def test_root_lock_ignores_client_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every root-level handler follows the configuration, not the state."""
    from plaid.viewer import paraview_session

    monkeypatch.setattr(
        paraview_session,
        "open_dataset_in_paraview",
        lambda _path: pytest.fail("ParaView must not be launched"),
    )
    server, service = _build_limited_server(
        tmp_path, monkeypatch, "root-lock", allow_root_change=False
    )
    service.add_hub_dataset("org/repo")
    state, ctrl = server.state, server.controller
    other_root = str(tmp_path / "b")

    state.allow_root_change = True
    state.datasets_root_text = state.browse_cwd = state.browse_parent = other_root
    state.hub_repo_input = "org/added"
    state.flush()

    ctrl.apply_datasets_root()
    ctrl.browse_select()
    state.browse_cwd = ""
    ctrl.open_browse_dialog()
    ctrl.browse_cd(other_root)
    ctrl.browse_up()
    ctrl.add_hub_repo()
    ctrl.remove_hub_repo("org/repo")
    ctrl.open_in_paraview()

    assert service.datasets_root == tmp_path / "a"
    assert service.hub_repos == ("org/repo",)
    assert state.browse_dialog is False
    assert state.browse_cwd == ""
    assert state.browse_entries == []


@pytest.mark.usefixtures("headless_trame_view")
def test_dataset_lock_ignores_client_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned dataset is restored and no handler serves another one."""
    from plaid.viewer import paraview_session

    launched: list[Path] = []
    monkeypatch.setattr(
        paraview_session,
        "open_dataset_in_paraview",
        lambda path: launched.append(path) or types.SimpleNamespace(port=8123),
    )
    server, service = _build_limited_server(
        tmp_path,
        monkeypatch,
        "dataset-lock",
        initial_dataset_id="ds",
        allow_dataset_change=False,
    )
    state, ctrl = server.state, server.controller

    # The other keys come first so their listeners run before ``dataset_id``.
    state.update(
        {
            "allow_dataset_change": True,
            "sample_id": "cursor",
            "show_globals": True,
            "local_dataset_ids": ["other"],
            "source_tab": "hub",
            "dataset_id": "other",
        }
    )
    state.flush()
    assert state.dataset_id == "ds"
    assert state.has_features is True
    assert "other" not in service._store_cache
    assert "other" not in service._feature_metadata

    # A handler called before the listener restored the selection.
    state.local_dataset_ids = ["other"]
    state.dataset_id = "other"
    ctrl.open_in_paraview()
    ctrl.apply_features()
    assert launched == []
    assert "other" not in service._feature_metadata

    # The datasets root is fixed too.
    state.datasets_root_text = str(tmp_path / "b")
    ctrl.apply_datasets_root()
    state.flush()
    assert service.datasets_root == tmp_path / "a"
    assert state.dataset_id == service.pinned_dataset_id == "ds"
    assert state.sample_count == 1


@pytest.mark.usefixtures("headless_trame_view")
def test_client_dataset_id_cannot_leave_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, service = _build_limited_server(tmp_path, monkeypatch, "dataset-path")
    for dataset_id in (str(tmp_path / "b" / "ds"), "../b/ds"):
        server.state.dataset_id = dataset_id
        server.state.flush()
        server.controller.apply_features()
        assert server.state.splits == []
        assert server.state.has_features is False
        assert dataset_id not in service._store_cache


@pytest.mark.usefixtures("headless_trame_view")
def test_root_change_refreshes_dataset_of_the_same_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The view follows the new root even when the dataset name is unchanged."""
    server, service = _build_limited_server(tmp_path, monkeypatch, "same-name")
    state = server.state
    assert (state.dataset_id, state.sample_count) == ("ds", 1)
    state.explore_names = ["Global/a_ds"]
    state.datasets_root_text = str(tmp_path / "b")
    server.controller.apply_datasets_root()
    state.flush()

    assert (state.dataset_id, state.sample_count) == ("ds", 3)
    assert state.explore_names == []
    assert service.list_available_features("ds") == ["Base_2_2/Zone/VertexFields/b_ds"]
    assert service.get_features("ds") == []
    assert state.status == f"Datasets root set to {tmp_path / 'b'}"


@pytest.mark.usefixtures("headless_trame_view")
def test_root_change_discards_running_globals_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Globals read from the previous root are not shown for the new one."""
    from trame.app import asynchronous

    server, service = _build_limited_server(tmp_path, monkeypatch, "globals-root")
    tasks: list[object] = []
    monkeypatch.setattr(asynchronous, "create_task", tasks.append)
    server.controller.extract_globals()

    def extract(*_args: object, **_kwargs: object) -> dict:
        """Change the root while the extraction is running."""
        service.set_datasets_root(tmp_path / "b")
        return {"train": [{"sample_id": "0", "values": {"Global/a_ds": 1.0}}]}

    monkeypatch.setattr(service, "extract_globals", extract)
    asyncio.run(tasks[0])
    assert server.state.explore_names == []
    assert server.state.explore_extracting is False


@pytest.mark.usefixtures("headless_trame_view")
@pytest.mark.parametrize(
    ("dataset_id", "expected", "source_tab"),
    [
        (None, "first", "local"),
        ("second", "second", "local"),
        ("org/second", "org/second", "hub"),
    ],
)
def test_started_server_selects_the_configured_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset_id: str | None,
    expected: str,
    source_tab: str,
) -> None:
    """The listeners that run when the server starts keep ``--dataset-id``."""
    from trame import app

    from plaid.storage.common import reader
    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import ParaviewArtifactService, PlaidDatasetService
    from plaid.viewer.trame_app.server import build_server

    def offline(*_args: object, **_kwargs: object) -> None:
        raise OSError("no network in tests")

    monkeypatch.setattr(reader, "load_infos_from_hub", offline)
    monkeypatch.setattr(reader, "load_metadata_from_hub", offline)
    monkeypatch.setattr("plaid.storage.init_streaming_from_hub", offline)
    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name=f"started-{dataset_id}", **kwargs),
    )
    for name in ("first", "second"):
        (tmp_path / "root" / name / "data").mkdir(parents=True)
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=tmp_path / "root", initial_dataset_id=dataset_id)
    )
    service.add_hub_dataset("org/first")
    service.add_hub_dataset("org/second")
    server = build_server(service, ParaviewArtifactService(service, tmp_path / "cache"))
    state = server.state

    async def start_and_stop() -> None:
        task = server.start(
            port=0,
            host="127.0.0.1",
            exec_mode="task",
            open_browser=False,
            show_connection_info=False,
        )
        try:
            await asyncio.wait_for(asyncio.shield(server.ready), 30)
            assert (state.dataset_id, state.source_tab) == (expected, source_tab)

            # Another tab still selects its first dataset.
            for tab, first in (("hub", "org/first"), ("local", "first")):
                if tab != state.source_tab:
                    state.source_tab = tab
                    state.flush()
                    assert state.dataset_id == first
        finally:
            await server.stop()
            await asyncio.wait_for(task, 30)

    asyncio.run(start_and_stop())


def _square_sample(
    index: int,
    fields: dict[tuple[str, float], dict[str, list[float]]],
) -> Sample:
    """Return a sample with a unit square, at ``(index, index)``, per base and time.

    Args:
        index: Position of the squares, and value of the Global ``load``.
        fields: Values of the point fields of each base and time.
    """
    import CGNS.PAT.cgnslib as CGL

    from plaid import Sample

    sample = Sample()
    square = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    for (base, time), values in fields.items():
        sample.init_base(2, 2, base, time=time)
        sample.init_zone(np.array([[4, 1, 0]]), base=base, time=time)
        sample.set_nodes(square + index, base=base, time=time)
        CGL.newElements(
            sample.get_zone(base=base, time=time),
            "Elements_QUAD_4",
            "QUAD_4",
            np.array([1, 1]),
            np.array([1, 2, 3, 4]),
        )
        for name, value in values.items():
            sample.add_field(name, np.array(value), base=base, time=time)
        sample.add_global("load", float(index), time=time)
    return sample


def _build_mesh_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: list[Sample],
    backend: str = "cgns",
) -> tuple[Any, Any]:
    """Save a dataset ``ds`` and build a server that really loads its meshes.

    Args:
        tmp_path: Parent of the datasets root and of the artifact cache.
        monkeypatch: Pytest fixture replacing the pipeline and the server name.
        samples: Samples of the split ``train``.
        backend: Storage backend of the dataset.

    Returns:
        The trame server and its VTK pipeline, which has no render window.
    """
    import vtk
    from trame import app

    from plaid.storage import save_to_disk
    from plaid.viewer.config import ViewerConfig
    from plaid.viewer.services import ParaviewArtifactService, PlaidDatasetService
    from plaid.viewer.trame_app import server as module
    from plaid.viewer.trame_app.vtk_pipeline import _VtkPipeline

    pipeline = _VtkPipeline.__new__(_VtkPipeline)
    pipeline.render_window = pipeline.reader = pipeline.camera_base = None
    pipeline.renderer = vtk.vtkRenderer()
    pipeline.mapper = vtk.vtkCompositePolyDataMapper()
    pipeline.actor = vtk.vtkActor()
    pipeline.actor.SetMapper(pipeline.mapper)
    pipeline.renderer.AddActor(pipeline.actor)
    pipeline.scalar_bar = vtk.vtkScalarBarActor()
    pipeline.lut = vtk.vtkLookupTable()
    monkeypatch.setattr(module, "_VtkPipeline", lambda: pipeline)
    get_server = app.get_server
    monkeypatch.setattr(
        app,
        "get_server",
        lambda **kwargs: get_server(name=str(tmp_path), **kwargs),
    )
    save_to_disk(
        tmp_path / "root" / "ds",
        samples.__getitem__,
        {"train": list(range(len(samples)))},
        backend=backend,
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path / "root"))
    server = module.build_server(
        service, ParaviewArtifactService(service, tmp_path / "cache")
    )
    server.state.ready()
    return server, pipeline


@pytest.mark.usefixtures("headless_trame_view")
@pytest.mark.parametrize("backend", ["cgns", "zarr", "hf_datasets"])
def test_base_of_any_name_and_globals_are_displayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Globals alone fill their panel; a ``Fluid`` base shows mesh and fields."""
    fields = {("Fluid", 0.0): {"p": [0.0, 1.0, 2.0, 3.0]}}
    server, pipeline = _build_mesh_server(
        tmp_path, monkeypatch, [_square_sample(i, fields) for i in range(2)], backend
    )
    state = server.state
    assert state.base_options == ["Fluid"]

    state.show_globals = True
    state.flush()
    assert state.status.startswith("Globals only")
    assert [entry["name"] for entry in state.sample_globals] == ["load"]

    state.active_base = "Fluid"
    state.flush()
    server.controller.select_all_features()
    state.flush()
    assert state.status == "Loaded sample ds:train:0"
    assert (state.base_options, state.active_base) == (["Fluid"], "Fluid")
    assert state.field_options == ["point:p"]
    assert pipeline.actor.GetBounds()[:4] == (0.0, 1.0, 0.0, 1.0)


@pytest.mark.usefixtures("headless_trame_view")
@pytest.mark.parametrize("backend", ["cgns", "zarr", "hf_datasets"])
def test_base_missing_from_the_first_sample_is_displayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Picking a base or a field keeps the current sample."""
    ramp = {"p": [0.0, 1.0, 2.0, 3.0]}
    fluid, solid = {("Fluid", 0.0): ramp}, {("Solid", 0.0): ramp}
    samples = [
        _square_sample(index, fields)
        for index, fields in enumerate([fluid, fluid | solid, solid])
    ]
    server, pipeline = _build_mesh_server(tmp_path, monkeypatch, samples, backend)
    state = server.state

    state.sample_index = 2
    state.flush()
    assert "Solid" in state.base_options
    state.active_base = "Solid"
    state.flush()
    assert state.status == "Loaded sample ds:train:2"
    assert (state.sample_index, state.active_base) == (2, "Solid")
    assert pipeline.actor.GetBounds()[:4] == (2.0, 3.0, 2.0, 3.0)
    server.controller.select_all_features()
    state.flush()
    assert (state.sample_index, state.field_options) == (2, ["point:p"])

    # The base is released by a sample without it, and offered again after.
    state.sample_index = 0
    state.flush()
    assert (state.sample_index, state.active_base) == (0, None)
    state.active_base = "Fluid"
    state.flush()
    assert state.status == "Loaded sample ds:train:0"
    state.active_base = None
    state.flush()
    state.sample_index = 1
    state.flush()
    assert state.base_options == ["Fluid", "Solid"]

    # A dataset is still opened at its first sample.
    state.dataset_id = None
    state.flush()
    state.dataset_id = "ds"
    state.flush()
    assert state.sample_index == 0


@pytest.mark.usefixtures("headless_trame_view")
@pytest.mark.parametrize("backend", ["cgns", "zarr", "hf_datasets"])
def test_field_of_a_later_time_is_offered_at_that_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """The list of fields follows the time, and the chosen field is kept."""
    p, late = [0.0, 1.0, 2.0, 3.0], [5.0, 6.0, 7.0, 9.0]
    sample = _square_sample(
        0,
        {
            ("Fluid", 0.0): {"p": p},
            ("Fluid", 1.0): {"late": late, "p": p},
            ("Fluid", 2.0): {"p": p},
        },
    )
    server, _pipeline = _build_mesh_server(tmp_path, monkeypatch, [sample], backend)
    state = server.state
    state.active_base = "Fluid"
    state.flush()
    server.controller.select_all_features()
    state.flush()
    assert (state.field_options, state.field) == (["point:p"], "point:p")

    state.time_index = 1
    state.flush()
    assert (state.field_options, state.field) == (["point:late", "point:p"], "point:p")
    state.field = "point:late"
    state.flush()
    assert state.field_range == [5.0, 9.0]

    state.time_index = 2
    state.flush()
    assert (state.field_options, state.field) == (["point:p"], "point:late")
    state.time_index = 1
    state.flush()
    assert (state.field, state.field_range) == ("point:late", [5.0, 9.0])


@pytest.mark.usefixtures("headless_trame_view")
def test_camera_frames_each_base_and_stays_between_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fields = {("Fluid", 0.0): {"p": [0.0] * 4}, ("Solid", 0.0): {"p": [0.0] * 4}}
    samples = [_square_sample(index, fields) for index in range(2)]
    # The bases are far from each other.
    for sample in samples:
        sample.set_nodes(sample.get_nodes(base="Solid") + 100.0, base="Solid")
    server, pipeline = _build_mesh_server(tmp_path, monkeypatch, samples)
    state, camera = server.state, pipeline.renderer.GetActiveCamera()
    state.active_base = "Fluid"
    state.flush()
    assert camera.GetFocalPoint() == pytest.approx((0.5, 0.5, 0.0))
    state.sample_index = 1
    state.flush()
    assert state.status == "Loaded sample ds:train:1"
    assert camera.GetFocalPoint() == pytest.approx((0.5, 0.5, 0.0))
    state.active_base = "Solid"
    state.flush()
    assert camera.GetFocalPoint() == pytest.approx((101.5, 101.5, 0.0))


@pytest.mark.usefixtures("headless_trame_view")
def test_field_without_any_number_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The legend of a field full of NaN is readable, and the next field too."""
    values = {"empty": [float("nan")] * 4, "p": [float("nan"), 1.0, 2.0, 3.0]}
    server, pipeline = _build_mesh_server(
        tmp_path, monkeypatch, [_square_sample(0, {("Fluid", 0.0): values})]
    )
    state = server.state
    state.active_base = "Fluid"
    state.flush()
    server.controller.select_all_features()
    state.flush()
    assert (state.field, state.field_range) == ("point:empty", [0.0, 1.0])
    assert state.color_range_error == (
        "No valid value of empty in this sample and time (missing or NaN)"
    )
    assert pipeline.lut.GetTableRange() == (0.0, 1.0)
    state.field = "point:p"
    state.flush()
    assert (state.field_range, state.color_range_error) == ([1.0, 3.0], "")


@pytest.mark.usefixtures("headless_trame_view")
def test_point_and_cell_fields_reach_the_mapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fields of the same name are coloured with their own support and range."""
    import vtk

    sample = _square_sample(0, {("Fluid", 0.0): {"v": [0.0, 1.0, 2.0, 3.0]}})
    sample.add_field("v", np.array([7.0]), base="Fluid", location="CellCenter")
    server, pipeline = _build_mesh_server(tmp_path, monkeypatch, [sample])
    state, mapper = server.state, pipeline.mapper
    state.active_base = "Fluid"
    state.flush()
    assert state.field_options == ["point:v", "cell:v"]
    assert mapper.GetScalarMode() == vtk.VTK_SCALAR_MODE_USE_POINT_FIELD_DATA
    assert mapper.GetScalarRange() == (0.0, 3.0)
    state.field = "cell:v"
    state.flush()
    assert mapper.GetScalarMode() == vtk.VTK_SCALAR_MODE_USE_CELL_FIELD_DATA
    assert mapper.GetScalarRange() == (7.0, 7.0)
    state.color_min_mode = state.color_max_mode = "Fix"
    state.color_min, state.color_max = "-1", "10"
    state.flush()
    assert mapper.GetScalarRange() == (-1.0, 10.0)
    assert pipeline.lut.GetTableRange() == (-1.0, 10.0)


def _pending_extraction(
    monkeypatch: pytest.MonkeyPatch, service: Any
) -> tuple[list[Any], threading.Event, threading.Event]:
    """Make extractions of Globals start, then wait for the test.

    Returns:
        The extraction tasks to run, the event set when an extraction starts and
        the one that lets it end.
    """
    from trame.app import asynchronous

    tasks: list[Any] = []
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(asynchronous, "create_task", tasks.append)

    def extract(*_args: object, **_kwargs: object) -> dict:
        started.set()
        assert release.wait(30)
        values = {f"Global/{name}": index for index, name in enumerate("abc")}
        return {"train": [{"sample_id": "0", "values": values}]}

    monkeypatch.setattr(service, "extract_globals", extract)
    return tasks, started, release


@pytest.mark.usefixtures("headless_trame_view")
def test_only_one_globals_extraction_runs_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, service = _build_limited_server(tmp_path, monkeypatch, "one-extraction")
    tasks, started, release = _pending_extraction(monkeypatch, service)

    async def scenario() -> None:
        server.controller.extract_globals()
        running = asyncio.create_task(tasks[0])
        assert await asyncio.to_thread(started.wait, 30)
        server.controller.extract_globals()
        assert len(tasks) == 1
        release.set()
        await running

    asyncio.run(scenario())
    assert len(server.state.explore_names) == 3
    server.controller.extract_globals()
    assert len(tasks) == 2
    tasks[1].close()


@pytest.mark.usefixtures("headless_trame_view")
@pytest.mark.parametrize(
    ("key", "value"), [("dataset_id", "other"), ("explore_time_step", "first")]
)
def test_globals_of_a_previous_selection_are_not_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    """The dataset or time step changes while the extraction is running."""
    server, service = _build_limited_server(tmp_path, monkeypatch, f"stale-{key}")
    tasks, started, release = _pending_extraction(monkeypatch, service)
    server.controller.extract_globals()

    async def scenario() -> None:
        running = asyncio.create_task(tasks[0])
        assert await asyncio.to_thread(started.wait, 30)
        server.state[key] = value
        server.state.flush()
        release.set()
        await running

    asyncio.run(scenario())
    assert server.state.explore_names == []
    assert server.state.explore_csv_url == ""
    assert server.state.explore_extracting is False


@pytest.mark.usefixtures("headless_trame_view")
def test_plot_axes_are_different_globals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, service = _build_limited_server(tmp_path, monkeypatch, "plot-axes")
    tasks, _started, release = _pending_extraction(monkeypatch, service)
    release.set()
    server.controller.extract_globals()
    asyncio.run(tasks[0])
    state = server.state
    a, b, c = state.explore_names

    def axes() -> tuple[str | None, ...]:
        return state.explore_x, state.explore_y, state.explore_z

    assert axes() == (a, b, c)
    # Globals are checked one by one.
    state.explore_selected_globals = [b]
    state.flush()
    assert axes() == (b, None, None)
    state.explore_selected_globals = [b, c]
    state.flush()
    assert axes() == (b, c, None)
    state.explore_x, state.explore_y = c, b
    state.explore_selected_globals = [a, b, c]
    state.flush()
    assert axes() == (c, b, a)
