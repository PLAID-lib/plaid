"""Tests of the viewer handlers without a trame server or a display.

Only the state and the controller of trame are real, so listeners run in the
order they have in the viewer. The dataset service and the rendering are fakes.
"""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("trame")

from trame_server.controller import Controller
from trame_server.state import State

from plaid.viewer.config import ViewerConfig
from plaid.viewer.models import SampleRef
from plaid.viewer.services import PlaidDatasetService
from plaid.viewer.trame_app import time_axis
from plaid.viewer.trame_app.dataset_sources import register_dataset_sources
from plaid.viewer.trame_app.features import register_features
from plaid.viewer.trame_app.globals_explorer import register_globals_explorer
from plaid.viewer.trame_app.navigation import register_navigation
from plaid.viewer.trame_app.time_axis import register_time_axis

MESH = "Base_2_2/Zone/GridCoordinates/CoordinateX"
FIELD = "Base_2_2/Zone/VertexFields/p"
OTHER_FIELD = "Base_3_3/Zone/VertexFields/q"
GLOBAL = "Global/omega"


class _Calls(list):
    """Ordered record of the calls made by the handlers."""

    def record(self, name: str, result: object = None):
        """Return a function that logs ``name`` and its positional arguments."""

        def call(*args: object, **_kwargs: object) -> object:
            self.append((name, *args) if args else name)
            return result

        return call


def _service(**methods: object) -> PlaidDatasetService:
    """Return a dataset service with ``methods`` replaced."""
    service = PlaidDatasetService(ViewerConfig())
    for name, method in methods.items():
        setattr(service, name, method)
    return service


def _fail(*_args: object, **_kwargs: object) -> None:
    raise RuntimeError("boom")


@pytest.fixture
def calls() -> _Calls:
    return _Calls()


@pytest.fixture
def server(calls: _Calls) -> types.SimpleNamespace:
    """State and controller of trame, with a recorded view update."""
    state = State(ready=True)
    state.update({"sample_id": None, "sample_index": 0})
    state.flush()
    controller = Controller()
    controller.view_update = calls.record("view_update")
    return types.SimpleNamespace(state=state, controller=controller, protocol=object())


# --- Navigation -------------------------------------------------------------


@pytest.fixture
def navigation(server, calls):
    """Handlers over ``ds`` (test: 1 sample, Train: 3) and the stream ``org/s``."""

    def advance(_dataset_id: str, _split: str | None) -> None:
        if service.remaining == 0:
            raise StopIteration
        service.remaining -= 1

    service = _service(
        remaining=2,
        get_dataset=lambda _id: types.SimpleNamespace(splits={"test": 1, "Train": 3}),
        is_streaming=lambda dataset_id: dataset_id == "org/s",
        list_samples=lambda _id: [
            types.SimpleNamespace(split=split, sample_id=str(index))
            for split, count in (("test", 1), ("Train", 3), (None, 2))
            for index in range(count)
        ],
        advance_stream_cursor=advance,
        reset_stream_cursor=calls.record("reset_cursor"),
    )
    refresh_splits, refresh_samples = register_navigation(
        server,
        service,
        calls.record("empty_scene"),
        calls.record("clear_scene"),
        calls.record("refresh_view"),
    )
    return types.SimpleNamespace(
        service=service, refresh_splits=refresh_splits, refresh_samples=refresh_samples
    )


def test_splits_prefer_train_and_refresh_an_unchanged_split(
    server, calls, navigation
) -> None:
    state = server.state
    state.dataset_id = "ds"
    navigation.refresh_splits()
    state.flush()
    assert (state.splits, state.split) == (["test", "Train"], "Train")
    assert not state.sample_ids  # Left to the listener of ``split``.

    navigation.refresh_splits()
    state.flush()
    assert state.sample_ids == ["0", "1", "2"]
    assert calls == ["refresh_view"]

    navigation.service.get_dataset = _fail
    navigation.refresh_splits()
    assert (state.splits, state.split) == ([], None)
    assert state.status == "Failed to load dataset: boom"

    calls.clear()
    state.dataset_id = None
    navigation.refresh_splits()
    assert calls == ["clear_scene"]


def test_samples_follow_the_split_and_force_a_refresh(
    server, calls, navigation
) -> None:
    state = server.state
    state.update({"dataset_id": "ds", "split": "Train"})
    navigation.refresh_samples()
    state.flush()
    assert (state.sample_count, state.sample_max_index, state.sample_id) == (3, 2, "0")
    assert calls == ["refresh_view"]

    # Both splits start with sample "0": the listener does not run.
    calls.clear()
    state.split = "__default__"
    navigation.refresh_samples()
    assert state.sample_ids == ["0", "1"]
    assert calls == ["refresh_view"]

    navigation.service.is_streaming = navigation.service.list_samples = _fail
    navigation.refresh_samples()
    assert (state.sample_ids, state.sample_id) == ([], None)
    assert state.status == "Failed to list samples: boom"


@pytest.mark.parametrize(
    ("index", "expected"), [(2, "2"), ("1", "1"), (99, "2"), (-3, "0"), (None, "0")]
)
def test_sample_index_is_clamped(server, navigation, index, expected) -> None:
    state = server.state
    state.update({"dataset_id": "ds", "split": "Train"})
    navigation.refresh_samples()
    state.flush()
    state.sample_index = index
    state.flush()
    assert (state.sample_index, state.sample_id) == (int(expected), expected)

    state.sample_ids = []
    state.sample_index = 7
    state.flush()
    assert (state.sample_index, state.sample_id) == (0, None)


def test_stream_next_moves_forward_until_exhausted(server, calls, navigation) -> None:
    state, ctrl = server.state, server.controller
    ctrl.stream_next()  # Not a stream yet.
    state.update({"dataset_id": "org/s", "split": "__default__"})
    navigation.refresh_samples()
    state.flush()
    assert calls == [("reset_cursor", "org/s", None), "empty_scene", "view_update"]
    assert (state.is_streaming, state.stream_position) == (True, -1)

    calls.clear()
    for _ in range(2):
        ctrl.stream_next()
        state.flush()
    assert (state.stream_position, state.sample_index) == (1, 1)
    assert (state.sample_count, state.sample_id) == (2, "cursor")
    assert calls == ["refresh_view", "refresh_view"]
    ctrl.stream_next()
    ctrl.stream_next()
    assert state.stream_exhausted is True
    assert state.status == "Stream exhausted."
    assert len(calls) == 2

    navigation.service.reset_stream_cursor = _fail
    navigation.refresh_samples()
    assert state.status == "Failed to reset stream cursor: boom"


def test_selecting_a_stream_loads_nothing_before_next(
    server, calls, navigation
) -> None:
    state, ctrl = server.state, server.controller
    state.update({"dataset_id": "ds", "split": "Train"})
    navigation.refresh_samples()
    state.sample_index = 2
    state.flush()

    calls.clear()
    state.dataset_id = "org/s"
    navigation.refresh_samples()
    state.flush()
    assert (state.stream_position, state.sample_index) == (-1, 0)
    assert navigation.service.remaining == 2

    # Each click loads its sample once, also when ``sample_id`` changes.
    for _ in range(2):
        calls.clear()
        ctrl.stream_next()
        state.flush()
        assert calls == ["refresh_view"]


def test_stream_index_cannot_go_back_or_past_the_end(server, calls, navigation) -> None:
    state = server.state
    state.update({"dataset_id": "org/s", "split": "train"})
    navigation.refresh_samples()
    state.flush()
    calls.clear()

    state.sample_index = 1
    state.flush()
    assert (state.stream_position, state.sample_count) == (1, 3)
    assert state.sample_max_index == 2
    assert calls == ["refresh_view"]

    state.sample_index = 0
    state.flush()
    assert state.sample_index == 1

    state.sample_index = 5
    state.flush()
    assert (state.sample_index, state.stream_exhausted) == (1, True)

    calls.clear()
    state.update({"dataset_id": None, "sample_index": 0})
    state.flush()
    assert (state.stream_position, calls) == (1, [])


# --- Time axis --------------------------------------------------------------


@pytest.fixture
def time_state(server, calls, monkeypatch):
    """Handlers over three time steps whose Globals are in the snapshot."""
    monkeypatch.setattr(
        time_axis,
        "_advance_reader_time",
        lambda _reader, value: calls.append(("time", value)),
    )
    state = server.state
    state.update(
        {
            "dataset_id": "ds",
            "split": "__default__",
            "sample_id": "0",
            "time_values": [0.0, 0.5, 2.0],
            "time_count": 3,
            "time_index": 0,
            "play_fps": 1000,
            "playing": False,
        }
    )
    state.flush()
    snapshot = {"static": [], "by_time": {}, "ref": None}
    service = _service(describe_globals=lambda _ref, time: [f"service {time}"])
    register_time_axis(
        server,
        service,
        types.SimpleNamespace(reader=object()),
        snapshot,
        calls.record("apply_pipeline"),
    )
    # Filled after registration, in place, as the sample loader does.
    snapshot["static"] = ["static"]
    snapshot["by_time"] = {value: [f"at {value}"] for value in state.time_values}
    ref = SampleRef(dataset_id="ds", split=None, sample_id="0")
    snapshot["ref"] = ref.encode()
    return types.SimpleNamespace(state=state, snapshot=snapshot, service=service)


@pytest.mark.parametrize(
    ("index", "expected"), [(1, 0.5), (99, 2.0), (-1, 0.0), ("x", 0.0)]
)
def test_time_index_redraws_and_reads_the_snapshot(
    calls, time_state, index, expected
) -> None:
    state = time_state.state
    state.time_index = index
    state.flush()
    assert state.current_time == expected
    assert state.sample_globals == [f"at {expected}"]
    assert calls == [("time", expected), "apply_pipeline"]
    assert state.loading is False


def test_globals_of_another_sample_come_from_the_service(time_state) -> None:
    state = time_state.state
    time_state.snapshot["ref"] = "another sample"
    state.time_index = 1
    state.flush()
    assert state.sample_globals == ["service 0.5"]

    time_state.service.describe_globals = _fail
    state.time_index = 2
    state.flush()
    assert state.sample_globals == ["service 0.5"]


def test_samples_without_time_axis_use_static_globals(
    server, calls, time_state
) -> None:
    state = time_state.state
    state.time_values = []
    state.time_index = 1
    state.flush()
    assert state.current_time is None
    server.controller.stop_playback()
    assert state.sample_globals == ["static"]
    assert calls == []


def test_playback_stops_at_the_end_without_loop(calls, time_state) -> None:
    state = time_state.state

    async def play() -> None:
        state.play_loop = False
        state.playing = True
        state.flush()
        while state.playing:
            await asyncio.sleep(0)

    asyncio.run(asyncio.wait_for(play(), 10))
    # One redraw per step: the listener of ``time_index`` stays out of the way.
    assert calls == [("time", 0.5), "apply_pipeline", ("time", 2.0), "apply_pipeline"]
    assert state.time_index == 2


def test_playback_loops_until_stopped(server, calls, time_state) -> None:
    state, ctrl = time_state.state, server.controller

    async def play() -> None:
        state.play_loop = True
        ctrl.toggle_play()
        state.flush()
        while len(calls) < 8:
            await asyncio.sleep(0)
        ctrl.stop_playback()
        state.flush()
        calls.clear()
        await asyncio.sleep(0.02)

    asyncio.run(asyncio.wait_for(play(), 10))
    assert (state.playing, state.time_index, state.current_time) == (False, 0, 0.0)
    assert calls == []


def test_playback_ends_when_the_time_axis_disappears(calls, time_state) -> None:
    state = time_state.state

    async def play() -> None:
        state.playing = True
        state.flush()
        state.time_count = 1
        while state.playing:
            await asyncio.sleep(0)

    asyncio.run(asyncio.wait_for(play(), 10))
    assert calls == []


# --- Features ---------------------------------------------------------------


@pytest.fixture
def features(server, calls):
    """Handlers over two bases with one field each and one Global."""
    service = _service(
        list_available_features=lambda _id: [FIELD, OTHER_FIELD],
        list_available_bases=lambda _id: ["Base_2_2", "Base_3_3"],
        list_globals_paths=lambda _id: [GLOBAL],
        list_base_paths=lambda _id, base: [
            path for path in (MESH, FIELD, f"{FIELD}_times") if path.startswith(base)
        ],
        set_features=calls.record("set_features"),
        is_streaming=lambda dataset_id: dataset_id == "org/s",
    )
    force = {"pending": False}
    refresh = register_features(server, service, force, calls.record("refresh_samples"))
    server.state.dataset_id = "ds"
    refresh()
    server.state.flush()
    force["pending"] = False
    return types.SimpleNamespace(service=service, force=force, refresh=refresh)


def test_new_dataset_starts_with_an_empty_filter(server, calls, features) -> None:
    state = server.state
    assert calls[0] == ("set_features", "ds", [])
    assert state.base_options == ["Base_2_2", "Base_3_3"]
    assert (state.active_base, state.show_globals) == (None, False)
    assert (state.available_features, state.has_features) == ([], True)

    features.service.list_available_bases = features.service.set_features = _fail
    features.refresh()
    assert state.base_options == []
    features.service.list_available_features = _fail
    features.refresh()
    assert state.has_features is False
    state.has_features = True
    state.dataset_id = None
    features.refresh()
    assert state.has_features is False


def test_base_and_globals_toggles_build_the_filter(server, calls, features) -> None:
    state = server.state
    calls.clear()
    state.active_base = "Base_2_2"
    state.flush()
    assert calls == [("set_features", "ds", [MESH]), "refresh_samples"]
    assert state.available_features == [FIELD]
    assert features.force == {"pending": True}

    # The checked field and its times survive the Globals switch.
    calls.clear()
    state.selected_features = [FIELD, OTHER_FIELD]
    state.show_globals = True
    state.flush()
    assert state.selected_features == [FIELD]
    assert calls == [
        ("set_features", "ds", [MESH, GLOBAL, FIELD, f"{FIELD}_times"]),
        "refresh_samples",
    ]


def test_new_dataset_resets_the_base_without_reloading(server, calls, features) -> None:
    state = server.state
    state.active_base = "Base_2_2"
    state.flush()
    calls.clear()
    features.refresh()
    state.flush()
    assert (state.active_base, state.available_features) == (None, [])
    assert calls == [("set_features", "ds", [])]


def test_field_buttons_apply_the_filter(server, calls, features) -> None:
    state, ctrl = server.state, server.controller
    state.active_base = "Base_2_2"
    state.show_globals = True
    state.flush()
    features.force["pending"] = False
    calls.clear()

    ctrl.select_all_features()
    assert calls == [
        ("set_features", "ds", [FIELD, MESH, f"{FIELD}_times", GLOBAL]),
        "refresh_samples",
    ]
    assert state.status == "Applied feature filter (4 selected)."
    assert features.force == {"pending": True}

    calls.clear()
    ctrl.clear_features()
    assert state.selected_features == []
    assert calls == [("set_features", "ds", [MESH, GLOBAL]), "refresh_samples"]


def test_filter_errors_do_not_reload_samples(server, calls, features) -> None:
    state, ctrl = server.state, server.controller
    features.service.list_base_paths = features.service.set_features = _fail
    calls.clear()
    state.active_base = "Base_2_2"
    state.flush()
    assert state.status == "Failed to set features: boom"
    state.status = ""
    ctrl.apply_features()
    assert state.status == "Failed to set features: boom"
    state.dataset_id = None
    ctrl.apply_features()
    state.show_globals = True
    state.flush()
    assert calls == []
    assert features.force == {"pending": False}


def test_split_change_resets_the_filter_except_for_streams(
    server, calls, features
) -> None:
    state = server.state
    state.active_base = "Base_2_2"
    state.selected_features = [FIELD]
    state.flush()
    calls.clear()
    state.split = "test"
    state.flush()
    assert (state.active_base, state.selected_features) == (None, [])
    assert state.available_features == []
    assert calls == [("set_features", "ds", []), "refresh_samples"]

    for dataset_id in ("org/s", None):
        calls.clear()
        state.dataset_id = dataset_id
        state.selected_features = [FIELD]
        state.split = f"split of {dataset_id}"
        state.flush()
        assert calls == ["refresh_samples"]
        assert state.selected_features == [FIELD]

    calls.clear()
    features.service.is_streaming = _fail
    state.dataset_id = "ds"
    state.split = "train"
    state.flush()
    assert calls == [("set_features", "ds", []), "refresh_samples"]


# --- Dataset sources --------------------------------------------------------


class _SourceService(PlaidDatasetService):
    """Datasets per root, without a disk. Pins and Hub repositories are real."""

    def __init__(self, **config: object) -> None:
        super().__init__(ViewerConfig(**config))
        self.roots = {"/a": ["one", "two"], "/b": ["one"], None: []}
        self.root: str | None = "/a"

    def list_datasets(self) -> list[types.SimpleNamespace]:
        return [
            types.SimpleNamespace(
                dataset_id=name, path=f"{self.root}/{name}", is_streaming="/" in name
            )
            for name in [*self.roots[self.root], *self.hub_repos]
        ]

    def set_datasets_root(self, path: str | None) -> str | None:
        if path not in self.roots:
            raise ValueError("no such root")
        self.root = path
        return path

    def list_subdirs(self, path: str | None) -> dict[str, object]:
        if path == "/forbidden":
            raise ValueError("outside the roots")
        return {"path": path or "/", "parent": "/" if path else None, "entries": []}


def _sources(server, calls, service: _SourceService) -> State:
    """Register the handlers with dataset ``one`` of root ``/a`` selected."""
    state = server.state
    state.update(
        {
            "source_tab": "local",
            "dataset_id": "one",
            "local_dataset_ids": ["one", "two"],
            "hub_dataset_ids": [],
            "browse_dialog": False,
        }
    )
    state.flush()
    register_dataset_sources(
        server,
        service,
        calls.record("features"),
        calls.record("splits"),
        calls.record("discard_globals"),
    )
    return state


CASCADE = ["discard_globals", "features", "splits"]


def test_dataset_change_refreshes_in_order(server, calls) -> None:
    state = _sources(server, calls, _SourceService())
    state.paraview_status = state.explore_global_filter = "old"
    state.dataset_id = "two"
    state.flush()
    assert calls == CASCADE
    assert (state.paraview_status, state.explore_global_filter) == ("", "")


def test_source_tab_selects_the_first_dataset(server, calls) -> None:
    state = _sources(server, calls, _SourceService())
    state.source_tab = "hub"
    state.flush()
    assert state.dataset_id is None
    assert calls == CASCADE
    calls.clear()
    state.hub_dataset_ids = []
    state.source_tab = "other"
    state.dataset_id = "one"
    state.flush()
    calls.clear()
    state.source_tab = "local"
    state.flush()
    assert calls == ["splits"]  # Same dataset: only the splits are refreshed.


def test_root_change_refreshes_a_dataset_of_the_same_name(server, calls) -> None:
    service = _SourceService()
    state, ctrl = _sources(server, calls, service), server.controller
    state.datasets_root_text = " /b "
    ctrl.apply_datasets_root()
    state.flush()
    assert calls == CASCADE
    assert (state.dataset_id, state.dataset_ids) == ("one", ["one"])
    assert (state.datasets_root_text, state.status) == ("/b", "Datasets root set to /b")

    state.datasets_root_text = "/missing"
    ctrl.apply_datasets_root()
    assert state.status == "Invalid datasets root: no such root"
    assert service.root == "/b"

    state.datasets_root_text = ""
    ctrl.apply_datasets_root()
    assert (state.dataset_id, state.dataset_ids) == (None, [])
    assert state.status == "Datasets root cleared."

    service.set_datasets_root = _fail
    ctrl.apply_datasets_root()
    assert state.status == "Failed to clear datasets root: boom"


def test_browse_dialog_selects_a_root(server, calls) -> None:
    service = _SourceService()
    state, ctrl = _sources(server, calls, service), server.controller
    state.datasets_root_text = "/a"
    ctrl.open_browse_dialog()
    assert (state.browse_cwd, state.browse_dialog) == ("/a", True)
    ctrl.browse_up()
    assert (state.browse_cwd, state.browse_parent) == ("/", "/")
    ctrl.browse_cd("/forbidden")
    assert state.status == "Cannot browse: outside the roots"
    ctrl.browse_cd("/b")
    ctrl.browse_select()
    assert (service.root, state.browse_dialog) == ("/b", False)


def test_hub_repositories_are_added_and_removed(server, calls) -> None:
    service = _SourceService()
    state, ctrl = _sources(server, calls, service), server.controller
    ctrl.add_hub_repo()
    assert state.status.startswith("Enter a Hugging Face repo id")
    state.hub_repo_input = "name"
    ctrl.add_hub_repo()
    assert state.status.startswith("Invalid repo id: ")

    state.hub_repo_input = "org/s"
    ctrl.add_hub_repo()
    state.flush()
    assert (state.dataset_id, state.hub_dataset_ids) == ("org/s", ["org/s"])
    assert (state.hub_repo_input, state.hub_repos) == ("", ["org/s"])
    assert state.status == "Streaming from org/s"
    assert calls == CASCADE

    ctrl.remove_hub_repo("org/s")
    state.flush()
    assert (state.dataset_id, state.hub_repos) == ("one", [])

    service.list_datasets = _fail
    state.datasets_root_text = "/b"
    ctrl.apply_datasets_root()
    assert (state.dataset_id, state.dataset_ids) == (None, [])


def test_pinned_dataset_is_restored(server, calls) -> None:
    service = _SourceService(allow_dataset_change=False)
    service.pin_dataset("two")
    state, ctrl = _sources(server, calls, service), server.controller
    state.dataset_id = "one"
    state.source_tab = "hub"
    state.flush()
    state.dataset_id = "other"
    state.flush()
    assert state.dataset_id == "two"
    state.source_tab = "local"
    state.flush()
    assert state.dataset_id == "two"
    calls.clear()

    # The datasets root and the Hub list are fixed too.
    state.update({"datasets_root_text": "/b", "hub_repo_input": "org/t"})
    ctrl.apply_datasets_root()
    ctrl.open_browse_dialog()
    ctrl.add_hub_repo()
    state.flush()
    assert (service.root, service.hub_repos) == ("/a", ())
    assert state.dataset_id == service.pinned_dataset_id == "two"
    assert (state.browse_dialog, calls) == (False, [])


def test_locked_root_ignores_every_handler(server, calls) -> None:
    service = _SourceService(allow_root_change=False)
    service.add_hub_dataset("org/s")
    state, ctrl = _sources(server, calls, service), server.controller
    state.update(
        {
            "allow_root_change": True,
            "datasets_root_text": "/b",
            "hub_repo_input": "org/t",
            "browse_parent": "/b",
        }
    )
    ctrl.apply_datasets_root()
    ctrl.open_browse_dialog()
    ctrl.browse_up()
    ctrl.add_hub_repo()
    ctrl.remove_hub_repo("org/s")
    ctrl.open_in_paraview()
    assert (service.root, service.hub_repos) == ("/a", ("org/s",))
    assert (state.browse_dialog, state.browse_cwd) == (False, None)
    assert calls == []


def test_open_in_paraview_reports_the_result(server, calls, monkeypatch) -> None:
    from plaid.viewer import paraview_session

    monkeypatch.setenv("PARAVIEW_EXEC", "/opt/paraview")
    session = types.SimpleNamespace(port=8123)
    monkeypatch.setattr(
        paraview_session, "open_dataset_in_paraview", calls.record("launch", session)
    )
    state, ctrl = _sources(server, calls, _SourceService()), server.controller
    ctrl.open_in_paraview()
    assert calls == [("launch", Path("/a/one"))]
    assert "8123" in state.paraview_status

    state.local_dataset_ids = ["gone"]
    state.dataset_id = "gone"
    ctrl.open_in_paraview()
    assert "no longer available" in state.paraview_status

    # A missing executable is told apart from another missing file.
    state.local_dataset_ids = ["one"]
    state.dataset_id = "one"
    for filename, message in (("/opt/paraview", "PARAVIEW_EXEC"), ("x", "Cannot open")):
        error = FileNotFoundError(2, "missing", filename)
        monkeypatch.setattr(
            paraview_session, "open_dataset_in_paraview", Mock(side_effect=error)
        )
        ctrl.open_in_paraview()
        assert message in state.paraview_status


# --- Globals ----------------------------------------------------------------


def test_csv_route_serves_current_exports_only(server, tmp_path) -> None:
    """A CSV link works until its Globals are dropped; others get a 404."""
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    records = {"train": [{"sample_id": "0", "values": {GLOBAL: 1.5}}]}
    service = _service(extract_globals=lambda *_a, **_k: records)
    state, ctrl = server.state, server.controller
    server.serve = {}
    state.update({"dataset_id": "ds", "explore_time_step": "last"})
    _, discard_globals = register_globals_explorer(server, service, tmp_path)
    app = web.Application()
    ctrl.on_server_bind(types.SimpleNamespace(app=app))

    async def get(url: str) -> web.StreamResponse:
        """Send a request to the handler that the router selects for ``url``."""
        match = await app.router.resolve(make_mocked_request("GET", url))
        assert match.http_exception is None, "no route matches the URL"
        request = make_mocked_request("GET", url, match_info=dict(match))
        return await match.handler(request)

    async def scenario() -> None:
        state.flush()  # else the new time step drops the Globals once extracted
        ctrl.extract_globals()
        async with asyncio.timeout(30):
            while state.explore_extracting:
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.01)
        assert state.explore_status.startswith("Extracted 1 samples")
        url = f"/{state.explore_csv_url}"
        assert (await get(url)).status == 200
        with pytest.raises(web.HTTPNotFound):
            await get(f"{url}-unknown")

        discard_globals()
        with pytest.raises(web.HTTPNotFound):
            await get(url)

    asyncio.run(scenario())
