"""Tests for dataset discovery and indexing in :class:`PlaidDatasetService`.

The service builds on ``plaid.storage.init_from_disk``. To keep these tests
lightweight and free from real CGNS/arrow fixtures, we monkey-patch that
function to return small in-memory stand-ins for ``dataset_dict`` and
``converter_dict``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from plaid.containers.sample import Sample
from plaid.viewer.config import ViewerConfig
from plaid.viewer.models import SampleRef
from plaid.viewer.services import PlaidDatasetService
from plaid.viewer.services.plaid_dataset_service import (
    _array_preview,
    _cached_service,
    _global_at_time,
    _safe_list_dir,
)


class _FakeDataset(list):
    """Minimal list-like stand-in for ``datasets.Dataset``."""


class _FakeConverter:
    def __init__(
        self,
        samples_by_index: dict[int, object],
        *,
        backend: str = "hf_datasets",
        variable_features: set[str] | None = None,
        constant_features: set[str] | None = None,
    ) -> None:
        self._samples = samples_by_index
        self.backend = backend
        self.variable_features = variable_features or set()
        self.constant_features = constant_features or set()
        self.feature_requests: list[list[str] | None] = []

    def to_plaid(self, dataset, index: int, features=None):  # noqa: ARG002
        self.feature_requests.append(list(features) if features is not None else None)
        return self._samples[index]


class _FlatGlobalsConverter(_FakeConverter):
    """Serve PLAID samples in the flat storage layout of hf_datasets/zarr.

    Values and ``_times`` companions are produced by the storage writer
    (:func:`build_sample_dict`), so the viewer's time slicing is exercised
    against the real on-disk format. ``constant_features`` are read from
    ``flat_cst`` (taken from the first sample), as ``Converter`` does.
    """

    def __init__(
        self,
        samples_by_index: dict[int, Sample],
        *,
        variable_features: set[str],
        constant_features: set[str] | None = None,
    ) -> None:
        from types import SimpleNamespace

        from plaid.storage.common.preprocessor import (
            build_sample_dict,
        )

        constant_features = set(constant_features or ())
        self._flat = {
            index: build_sample_dict(sample)[0]
            for index, sample in samples_by_index.items()
        }
        stored = set().union(*map(set, self._flat.values()))
        companions = {f"{f}_times" for f in variable_features | constant_features}
        super().__init__(
            samples_by_index,
            variable_features={
                *variable_features,
                *(companions & stored) - {f"{f}_times" for f in constant_features},
                *({"Global", "Global_times"} & stored),
            },
            constant_features={
                *constant_features,
                *({f"{f}_times" for f in constant_features} & stored),
            },
        )
        first = self._flat[min(self._flat)]
        self.flat_cst = {f: first.get(f) for f in self.constant_features}
        self.variable_requests: list[list[str]] = []
        self.backend_spec = SimpleNamespace(to_var_sample_dict=self._read)

    def _read(self, _dataset, index: int, *, features):
        self.variable_requests.append(list(features))
        return {feature: self._flat[index].get(feature) for feature in features}


def _global_sample(values: dict[str, object]) -> Sample:
    """Build a single-time PLAID sample from Global names to values."""
    sample = Sample()
    for name, value in values.items():
        if value is not None:
            sample.add_global(name, value)
    return sample


class _FakeGlobalSample:
    """Minimal Global-only sample with the same retrieval interface as Sample."""

    def __init__(self, values: dict[str, object]) -> None:
        self._values = values

    def get_all_time_values(self):
        return [0.0]

    def get_global_names(self):
        return list(self._values)

    def get_global(self, name: str, time: float | None = None):  # noqa: ARG002
        return self._values[name]


def _make_dataset_dir(root: Path, name: str) -> Path:
    base = root / name
    (base / "data").mkdir(parents=True, exist_ok=True)
    return base


def test_small_helpers_cover_edge_cases(tmp_path: Path) -> None:
    import numpy as np

    assert _safe_list_dir(tmp_path / "missing") == []
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    assert [p.name for p in _safe_list_dir(tmp_path)] == ["a", "b"]
    assert _array_preview(None) is None
    assert _array_preview([]) == "[]"
    assert "total 8 values" in (_array_preview(np.arange(8), max_items=3) or "")
    assert _array_preview(np.array(["one", "two"])) == "['one', 'two']"
    assert _array_preview(np.array([b"h", b"i"], dtype="S1")) == "hi"
    assert _array_preview(np.array(["h", "i"], dtype="U1")) == "hi"

    class BadArray:
        def __array__(self, *_args):
            raise RuntimeError("bad")

    assert _array_preview(BadArray()) is None


def _install_fake_init_from_disk(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, tuple[dict, dict]],
) -> None:
    """Patch ``plaid.storage.init_from_disk`` to return per-directory fixtures."""

    def _fake(path: str):
        base_name = Path(path).name
        return payload[base_name]

    import plaid.storage as storage

    monkeypatch.setattr(storage, "init_from_disk", _fake)


def test_list_datasets_returns_all_subdirectories_with_data(tmp_path: Path) -> None:
    _make_dataset_dir(tmp_path, "ds_a")
    _make_dataset_dir(tmp_path, "ds_b")
    (tmp_path / "not_a_dataset").mkdir()  # missing data/ subfolder
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ids = {d.dataset_id for d in service.list_datasets()}
    assert ids == {"ds_a", "ds_b"}


def test_service_properties_and_dataset_listing_metadata(tmp_path: Path) -> None:
    ds = _make_dataset_dir(tmp_path, "ds")
    (tmp_path / "file").write_text("x")
    (ds / "infos.json").write_text("{}")
    (ds / "problem_definitions").mkdir()
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=tmp_path, browse_roots=(tmp_path,))
    )
    assert service.datasets_root == tmp_path
    assert service.browse_roots == (tmp_path.resolve(),)
    info = service.list_datasets()[0]
    assert info.has_infos is True
    assert info.has_problem_definitions is True
    assert service.hub_repos == ()


def test_list_samples_uses_converter_to_plaid_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    dataset_dict = {
        "train": _FakeDataset(range(2)),
        "test": _FakeDataset(range(1)),
    }
    converter_dict = {
        "train": _FakeConverter({0: object(), 1: object()}),
        "test": _FakeConverter({0: object()}),
    }
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    refs = service.list_samples("ds")
    assert len(refs) == 3
    assert {(r.split, r.sample_id) for r in refs} == {
        ("train", "0"),
        ("train", "1"),
        ("test", "0"),
    }


def test_load_sample_calls_converter_to_plaid_with_integer_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    target = object()
    dataset_dict = {"train": _FakeDataset(range(3))}
    converter_dict = {"train": _FakeConverter({2: target})}
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="2")
    assert service.load_sample(ref) is target


def test_get_dataset_reports_split_counts_from_dataset_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    dataset_dict = {
        "train": _FakeDataset(range(3)),
        "test": _FakeDataset(range(2)),
    }
    converter_dict = {
        "train": _FakeConverter({}),
        "test": _FakeConverter({}),
    }
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    detail = service.get_dataset("ds")
    assert detail.splits == {"train": 3, "test": 2}


def test_extract_globals_reads_only_split_globals_with_converter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Global values are read from flat storage without building a Sample."""
    import numpy as np

    _make_dataset_dir(tmp_path, "ds")
    datasets = {"train": _FakeDataset([0, 1]), "test": _FakeDataset([0])}
    converters = {
        "train": _FlatGlobalsConverter(
            {
                0: _global_sample({"a": 1, "vector": np.array([1, 2])}),
                1: _global_sample({"a": None, "vector": np.array([3])}),
            },
            variable_features={"Global/a", "Global/vector", "Field/large"},
        ),
        "test": _FlatGlobalsConverter(
            {0: _global_sample({"a": 9, "constant_test": "case"})},
            variable_features={"Global/a", "Field/large"},
            constant_features={"Global/constant_test"},
        ),
    }
    _install_fake_init_from_disk(monkeypatch, {"ds": (datasets, converters)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    result = service.extract_globals("ds", time_step="first")
    train = [record["values"] for record in result["train"]]
    assert [record["sample_id"] for record in result["train"]] == ["0", "1"]
    assert train[0]["Global/a"] == 1
    assert train[0]["Global/vector"].tolist() == [1, 2]
    assert "Global/a" not in train[1]  # Missing values are not invented.
    assert train[1]["Global/vector"] == 3
    test = result["test"][0]["values"]
    assert test["Global/a"] == 9
    assert test["Global/constant_test"].tobytes() == b"case"
    for converter in converters.values():
        assert converter.feature_requests == []  # No PLAID Sample conversion.
    assert (
        converters["train"].variable_requests
        == [
            [
                "Global",
                "Global_times",
                "Global/a",
                "Global/a_times",
                "Global/vector",
                "Global/vector_times",
            ],
        ]
        * 2
    )
    assert all(
        not feature.startswith("Field")
        for request in converters["test"].variable_requests
        for feature in request
    )


@pytest.mark.parametrize(
    ("time_step", "expected"),
    [("first", [1, 2]), ("last", [7, 8])],
)
def test_extract_globals_selects_converted_sample_time_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, time_step: str, expected: list[int]
) -> None:
    """Select the first or last time from a converted PLAID sample."""
    import numpy as np

    _make_dataset_dir(tmp_path, "ds")
    sample = Sample()
    sample.add_global("vector", np.array([1, 2]), time=0.0)
    sample.add_global("vector", np.array([7, 8]), time=5.0)
    sample.add_global("constant", 42, time=0.0)
    sample.add_global("constant", 42, time=5.0)
    sample.add_global("late_only", 3, time=5.0)
    converter = _FlatGlobalsConverter(
        {0: sample},
        variable_features={"Global/vector", "Global/late_only"},
        constant_features={"Global/constant"},
    )
    _install_fake_init_from_disk(
        monkeypatch, {"ds": ({"train": _FakeDataset([0])}, {"train": converter})}
    )
    records = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path)).extract_globals(
        "ds", time_step=time_step
    )["train"]
    assert records[0]["sample_id"] == "0"
    assert records[0]["values"]["Global/vector"].tolist() == expected
    assert records[0]["values"]["Global/constant"] == 42
    assert records[0]["values"]["Global/late_only"] == (
        None if time_step == "first" else 3
    )
    assert converter.feature_requests == []
    assert len(converter.variable_requests) == 1


def test_extract_globals_selects_time_per_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each converted sample chooses its own earliest and latest time."""
    _make_dataset_dir(tmp_path, "ds")
    first_sample = Sample()
    first_sample.add_global("a", 4, time=0.0)
    first_sample.add_global("a", 8, time=2.0)
    second_sample = Sample()
    second_sample.add_global("a", 10, time=3.0)
    second_sample.add_global("a", 12, time=7.0)
    converter = _FlatGlobalsConverter(
        {0: first_sample, 1: second_sample}, variable_features={"Global/a"}
    )
    _install_fake_init_from_disk(
        monkeypatch, {"ds": ({"train": _FakeDataset([0, 1])}, {"train": converter})}
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    first = service.extract_globals("ds", time_step="first")["train"]
    last = service.extract_globals("ds", time_step="last")["train"]
    assert [record["values"]["Global/a"] for record in first] == [4, 10]
    assert [record["values"]["Global/a"] for record in last] == [8, 12]
    assert converter.feature_requests == []
    assert len(converter.variable_requests) == 4


@pytest.mark.parametrize(
    ("time_step", "expected"),
    [("first", 0.0), ("last", 300.0)],
)
def test_extract_globals_uses_split_constant_features(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    time_step: str,
    expected: float,
) -> None:
    """Include split constants in selective conversion at the chosen time."""
    from plaid.viewer.global_plots import global_names

    _make_dataset_dir(tmp_path, "ds")
    sample = Sample()
    sample.add_global("y-force", 0.0, time=0.0)
    sample.add_global("y-force", 300.0, time=300.0)
    sample.add_global("case", "test", time=0.0)
    sample.add_global("case", "test", time=300.0)
    converter = _FlatGlobalsConverter(
        {0: sample},
        variable_features={"Global/y-force", "Mesh/coordinates"},
        constant_features={"Global/case"},
    )
    _install_fake_init_from_disk(
        monkeypatch, {"ds": ({"train": _FakeDataset([0])}, {"train": converter})}
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    records = service.extract_globals("ds", time_step=time_step)
    selected = records["train"][0]["values"]
    assert selected["Global/y-force"] == expected
    assert selected["Global/case"].tobytes().decode("ascii") == "test"
    assert global_names(records) == ["Global/y-force"]
    assert converter.feature_requests == []
    assert all(
        feature.startswith("Global")
        for request in converter.variable_requests
        for feature in request
    )


def test_extract_globals_selects_cgns_sample_time_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read the selected sample time instead of its default time."""
    _make_dataset_dir(tmp_path, "ds")
    sample = Sample()
    sample.add_global("early", 1.0, time=1.0)
    sample.add_global("late", 9.0, time=5.0)
    converter = _FakeConverter(
        {0: sample}, backend="cgns", variable_features={"Global/early", "Global/late"}
    )
    _install_fake_init_from_disk(
        monkeypatch,
        {"ds": ({"train": _FakeDataset([sample])}, {"train": converter})},
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    first = service.extract_globals("ds", time_step="first")["train"][0]["values"]
    last = service.extract_globals("ds", time_step="last")["train"][0]["values"]
    assert first == {"Global/early": 1.0, "Global/late": None}
    assert last == {"Global/early": None, "Global/late": 9.0}
    assert converter.feature_requests == [None, None]


def test_extract_globals_rejects_invalid_time_step(tmp_path: Path) -> None:
    """Reject unsupported selectors instead of silently picking a step."""
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    with pytest.raises(ValueError, match="Invalid Global time step"):
        service.extract_globals("ds", time_step="middle")


def test_extract_globals_rejects_streaming_dataset(tmp_path: Path) -> None:
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset("org/stream")
    with pytest.raises(ValueError, match="unavailable for streaming"):
        service.extract_globals("org/stream")


def test_extract_globals_without_globals_does_not_decode_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    converter = _FakeConverter({0: RuntimeError("must not decode")})
    datasets = {"train": _FakeDataset([0])}
    _install_fake_init_from_disk(monkeypatch, {"ds": (datasets, {"train": converter})})
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert service.extract_globals("ds") == {
        "train": [{"sample_id": "0", "values": {}}]
    }
    assert converter.feature_requests == []


def test_extract_globals_supports_cgns_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CGNS keeps its historical unfiltered conversion path."""
    _make_dataset_dir(tmp_path, "ds")
    sample = _FakeGlobalSample({"energy": 2.5})
    converter = _FakeConverter(
        {0: sample}, backend="cgns", variable_features={"Global/energy"}
    )
    _install_fake_init_from_disk(
        monkeypatch, {"ds": ({"train": _FakeDataset([sample])}, {"train": converter})}
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    values = service.extract_globals("ds")["train"][0]["values"]
    assert values == {"Global/energy": 2.5}
    assert converter.feature_requests == [None]


def test_extract_globals_reports_progress_for_each_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report each sample and a final completion event, even for empty splits."""
    _make_dataset_dir(tmp_path, "ds")
    datasets = {"train": _FakeDataset([0, 1]), "test": _FakeDataset([])}
    converters = {split: _FakeConverter({}) for split in datasets}
    _install_fake_init_from_disk(monkeypatch, {"ds": (datasets, converters)})
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    updates: list[tuple[str, int, int]] = []

    assert service.extract_globals(
        "ds", progress=lambda split, index, total: updates.append((split, index, total))
    ) == {
        "train": [
            {"sample_id": "0", "values": {}},
            {"sample_id": "1", "values": {}},
        ],
        "test": [],
    }
    assert updates == [
        ("train", 0, 2),
        ("train", 1, 2),
        ("train", 2, 2),
        ("test", 0, 0),
    ]


def test_global_at_time_without_value() -> None:
    """A Global that exists without value at one time does not borrow another one."""
    import numpy as np

    spec = np.array([[0.0, 0, -1], [1.0, -1, -1]])
    assert _global_at_time([4.0], spec, 0.0) == 4.0
    assert _global_at_time([4.0], spec, 1.0) is None


def test_global_at_time_handles_missing_steps_and_matrix_values() -> None:
    """Flat Globals select matching time blocks and keep matrix row layout."""
    import numpy as np

    one_step = np.array([[1.0, 0, -1]])
    assert _global_at_time([4, 5], one_step, 2.0) is None
    multiple_steps = np.array([[1.0, 0, 1], [3.0, 1, -1]])
    assert _global_at_time([4, 5], multiple_steps, 2.0) is None
    np.testing.assert_array_equal(
        _global_at_time(np.array([[1, 2, 3], [4, 5, 6]]), multiple_steps, 3.0),
        [[2, 3], [5, 6]],
    )


def test_globals_at_time_step_without_times_returns_empty(tmp_path: Path) -> None:
    """A Global without a time specification cannot define a first step."""
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert (
        service._globals_at_time_step({"Global/a": 3}, ["Global/a"], {}, "first") == {}
    )


def test_describe_non_visual_bases_lists_zoneless_bases_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bases that carry no ``Zone_t`` child are reported with their arrays."""
    import types

    import numpy as np
    from CGNS.PAT import cgnskeywords as CK

    _make_dataset_dir(tmp_path, "ds")

    # Build a minimal CGNS tree with one visual base (has a zone) and one
    # non-visual base (only DataArrays under a UserDefinedData_t node).
    pressure = np.array([1.5], dtype=np.float32)
    visual_base = ["Geom", None, [["Zone1", None, [], CK.Zone_ts]], CK.CGNSBase_ts]
    aux_base = [
        "Constants",
        None,
        [
            [
                "UD",
                None,
                [["Pressure", pressure, [], CK.DataArray_ts]],
                "UserDefinedData_t",
            ],
        ],
        CK.CGNSBase_ts,
    ]
    tree = ["CGNSTree", None, [visual_base, aux_base], "CGNSTree_t"]

    sample = types.SimpleNamespace(data={0.0: tree})

    dataset_dict = {"train": _FakeDataset(range(1))}
    converter_dict = {"train": _FakeConverter({0: sample})}
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    summary = service.describe_non_visual_bases(ref)

    assert list(summary.keys()) == ["Constants"]
    entries = summary["Constants"]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["name"] == "Pressure"
    assert entry["shape"] == [1]
    assert "float32" in entry["dtype"]
    assert "1.5" in entry["preview"]


def test_describe_non_visual_bases_returns_empty_for_sample_without_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    _make_dataset_dir(tmp_path, "ds")
    sample = types.SimpleNamespace(features=types.SimpleNamespace(data={}))
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: sample})},
            )
        },
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    assert service.describe_non_visual_bases(ref) == {}


def test_load_sample_rejects_non_integer_sample_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    dataset_dict = {"train": _FakeDataset(range(1))}
    converter_dict = {"train": _FakeConverter({0: object()})}
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="not-an-int")
    with pytest.raises(ValueError):
        service.load_sample(ref)


def test_set_datasets_root_rejects_outside_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=sandbox, browse_roots=(sandbox,))
    )
    with pytest.raises(ValueError, match="outside the allowed browse roots"):
        service.set_datasets_root(outside)


def test_set_datasets_root_updates_config(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    sub = sandbox / "sub"
    sub.mkdir()
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=sandbox, browse_roots=(sandbox,))
    )
    resolved = service.set_datasets_root(sub)
    assert resolved == sub.resolve()
    assert service.datasets_root == sub.resolve()


def test_set_datasets_root_clear_and_rejects_non_directory(tmp_path: Path) -> None:
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=tmp_path, browse_roots=(tmp_path,))
    )
    assert service.set_datasets_root(None) is None
    assert service.datasets_root is None
    with pytest.raises(ValueError):
        service.set_datasets_root(tmp_path / "missing")


def test_set_datasets_root_forgets_datasets_of_the_same_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from plaid.storage.common import reader as reader_mod

    for name in ("a", "b"):
        _make_dataset_dir(tmp_path / name, "ds")
    monkeypatch.setattr(reader_mod, "load_infos_from_disk", lambda _path: None)
    monkeypatch.setattr(
        reader_mod,
        "load_metadata_from_disk",
        lambda path: ({}, {f"Global/{Path(path).parent.name}": None}, {"s": {}}, {}),
    )
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=tmp_path / "a", browse_roots=(tmp_path,))
    )
    assert service.list_globals_paths("ds") == ["Global/a"]
    service.set_features("ds", ["Global/a"])
    service.set_datasets_root(tmp_path / "b")
    assert service.list_globals_paths("ds") == ["Global/b"]
    assert service._split_feature_keys("ds", "s") == {"Global/b"}
    assert service.get_features("ds") is None


def test_list_subdirs_returns_entries(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (sandbox / "a").mkdir()
    (sandbox / "b").mkdir()
    (sandbox / "b" / "data").mkdir()
    (sandbox / "b" / "problem_definitions").mkdir()
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=sandbox, browse_roots=(sandbox,))
    )
    listing = service.list_subdirs(sandbox)
    names = {e["name"] for e in listing["entries"]}
    assert names == {"a", "b"}
    plaid_entry = next(e for e in listing["entries"] if e["name"] == "b")
    assert plaid_entry["is_plaid_candidate"] is True


def test_list_subdirs_default_hidden_files_and_parent(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    nested = sandbox / "nested"
    nested.mkdir(parents=True)
    (nested / ".hidden").mkdir()
    (nested / "file.txt").write_text("x")
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=sandbox, browse_roots=(sandbox,))
    )
    root_listing = service.list_subdirs(None)
    assert root_listing["path"] == str(sandbox.resolve())
    nested_listing = service.list_subdirs(nested)
    assert nested_listing["parent"] == str(sandbox.resolve())
    assert nested_listing["entries"] == []
    with pytest.raises(ValueError):
        service.list_subdirs(nested / "missing")


def test_list_subdirs_parent_when_browse_roots_overlap(tmp_path: Path) -> None:
    outer = tmp_path / "outer"
    inner = outer / "inner"
    inner.mkdir(parents=True)
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=inner, browse_roots=(outer, inner))
    )
    listing = service.list_subdirs(inner)
    assert listing["parent"] == str(outer.resolve())


def test_list_subdirs_rejects_outside_sandbox(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    service = PlaidDatasetService(
        ViewerConfig(datasets_root=sandbox, browse_roots=(sandbox,))
    )
    with pytest.raises(ValueError, match="outside the allowed browse roots"):
        service.list_subdirs(outside)


# ---------------------------------------------------------------------------
# Hugging Face Hub streaming
# ---------------------------------------------------------------------------


def _install_fake_init_streaming_from_hub(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, tuple[dict, dict]],
) -> None:
    """Patch ``plaid.storage.init_streaming_from_hub`` to return fixtures."""

    def _fake(repo_id: str):
        return payload[repo_id]

    import plaid.storage as storage

    monkeypatch.setattr(storage, "init_streaming_from_hub", _fake, raising=False)


def test_add_hub_dataset_rejects_invalid_repo_id(tmp_path: Path) -> None:
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    with pytest.raises(ValueError):
        service.add_hub_dataset("")
    with pytest.raises(ValueError):
        service.add_hub_dataset("missing-slash")
    for repo_id in ("/abs/path", "../up", "org/..", "./here", "a/b/c"):
        with pytest.raises(ValueError):
            service.add_hub_dataset(repo_id)
    assert service.hub_repos == ()


def test_add_hub_dataset_is_listed_alongside_local(tmp_path: Path) -> None:
    _make_dataset_dir(tmp_path, "local_ds")
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset("PLAID-lib/VKI-LS59")
    entries = service.list_datasets()
    ids = {d.dataset_id: d.is_streaming for d in entries}
    assert ids == {"local_ds": False, "PLAID-lib/VKI-LS59": True}
    # Idempotent add
    service.add_hub_dataset("PLAID-lib/VKI-LS59")
    assert len(service.list_datasets()) == 2


def test_list_samples_streams_from_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "PLAID-lib/VKI-LS59"
    dataset_dict = {
        "train": _FakeDataset(range(2)),
    }
    converter_dict = {
        "train": _FakeConverter({0: object(), 1: object()}),
    }
    _install_fake_init_streaming_from_hub(
        monkeypatch, {repo_id: (dataset_dict, converter_dict)}
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    refs = service.list_samples(repo_id)
    assert {(r.split, r.sample_id) for r in refs} == {
        ("train", "0"),
        ("train", "1"),
    }


def test_remove_hub_dataset_clears_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/ds"
    _install_fake_init_streaming_from_hub(
        monkeypatch,
        {
            repo_id: (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: object()})},
            )
        },
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    service.list_samples(repo_id)  # populates cache
    assert repo_id in service._store_cache
    service._split_feature_metadata[repo_id] = {"train": {"old"}}
    service.remove_hub_dataset(repo_id)
    assert repo_id not in service._store_cache
    assert repo_id not in service._split_feature_metadata
    assert repo_id not in [d.dataset_id for d in service.list_datasets()]


# ---------------------------------------------------------------------------
# Streaming cursor behaviour (IterableDataset without __len__)
# ---------------------------------------------------------------------------


class _FakeIterableDataset:
    """Stand-in for ``datasets.IterableDataset`` - no ``__len__``."""

    def __init__(self, records: list[object]) -> None:
        self._records = records

    def __iter__(self):
        return iter(self._records)


class _FakeStreamingConverter:
    """Converter exposing ``sample_to_plaid`` (streaming API)."""

    def __init__(self, mapping: dict[int, object]) -> None:
        # Maps the raw record itself to a PLAID sample, using id() lookup
        # so we can assert the correct record was forwarded.
        self._mapping = mapping

    def sample_to_plaid(self, record):
        return self._mapping[record]

    # Intentionally no ``to_plaid`` method: streaming paths must not use it.


def _install_fake_streaming_dataset(
    monkeypatch: pytest.MonkeyPatch, repo_id: str
) -> tuple[list[object], dict[int, object]]:
    """Register a 3-record streaming dataset and return (records, mapping)."""
    records = [object(), object(), object()]
    mapping = {rec: object() for rec in records}
    dataset_dict = {"train": _FakeIterableDataset(records)}
    converter_dict = {"train": _FakeStreamingConverter(mapping)}
    _install_fake_init_streaming_from_hub(
        monkeypatch, {repo_id: (dataset_dict, converter_dict)}
    )
    return records, mapping


def test_streaming_dataset_is_detected_as_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/stream"
    _install_fake_streaming_dataset(monkeypatch, repo_id)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    assert service.is_streaming(repo_id) is True
    # Splits without __len__ report a ``None`` count in the detail view.
    detail = service.get_dataset(repo_id)
    assert detail.splits == {"train": None}


def test_is_streaming_returns_true_when_hub_open_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset("org/broken")

    def broken(_dataset_id: str):
        raise RuntimeError("network")

    monkeypatch.setattr(service, "_open", broken)
    assert service.is_streaming("org/broken") is True


def test_list_samples_emits_single_cursor_ref_for_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/stream"
    _install_fake_streaming_dataset(monkeypatch, repo_id)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    refs = service.list_samples(repo_id)
    # Streaming splits surface a single synthetic reference using the
    # sentinel sample id, regardless of how many records the stream holds.
    assert len(refs) == 1
    assert refs[0].sample_id == "cursor"
    assert refs[0].split == "train"


def test_advance_stream_cursor_walks_records_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/stream"
    records, mapping = _install_fake_streaming_dataset(monkeypatch, repo_id)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)

    # No sample fetched yet.
    assert service.stream_cursor_position(repo_id, "train") == -1

    ref0 = service.advance_stream_cursor(repo_id, "train")
    assert service.stream_cursor_position(repo_id, "train") == 0
    # ``load_sample`` must materialise the record that the cursor just
    # consumed, going through ``converter.sample_to_plaid``.
    sample0 = service.load_sample(ref0)
    assert sample0 is mapping[records[0]]

    # Advancing again moves forward and does not re-consume the first
    # record.
    ref1 = service.advance_stream_cursor(repo_id, "train")
    assert service.stream_cursor_position(repo_id, "train") == 1
    assert service.load_sample(ref1) is mapping[records[1]]


def test_advance_stream_cursor_raises_when_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/stream"
    _install_fake_streaming_dataset(monkeypatch, repo_id)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    # Three records in the fake stream; the fourth advance must stop.
    for _ in range(3):
        service.advance_stream_cursor(repo_id, "train")
    with pytest.raises(StopIteration):
        service.advance_stream_cursor(repo_id, "train")


def test_reset_stream_cursor_rewinds_to_first_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/stream"
    records, mapping = _install_fake_streaming_dataset(monkeypatch, repo_id)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    service.advance_stream_cursor(repo_id, "train")
    service.advance_stream_cursor(repo_id, "train")
    assert service.stream_cursor_position(repo_id, "train") == 1

    service.reset_stream_cursor(repo_id, "train")
    assert service.stream_cursor_position(repo_id, "train") == -1
    ref = service.advance_stream_cursor(repo_id, "train")
    assert service.load_sample(ref) is mapping[records[0]]


def test_build_cursor_split_alias_and_missing_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/stream"
    records = [object()]
    _install_fake_init_streaming_from_hub(
        monkeypatch,
        {
            repo_id: (
                {"only": _FakeIterableDataset(records)},
                {"only": _FakeStreamingConverter({records[0]: object()})},
            )
        },
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)

    cursor = service._build_cursor(repo_id, None)
    assert next(cursor.iterator) is records[0]

    service._store_cache[repo_id] = (
        {"a": _FakeIterableDataset([]), "b": _FakeIterableDataset([])},
        {"a": object(), "b": object()},
    )
    with pytest.raises(KeyError):
        service._build_cursor(repo_id, "missing")


# ---------------------------------------------------------------------------
# Feature filtering
# ---------------------------------------------------------------------------


def _install_fake_metadata(
    monkeypatch: pytest.MonkeyPatch,
    *,
    variable_schema: dict[str, object],
    constant_schema: dict[str, dict[str, object]],
) -> None:
    """Patch metadata and infos readers so tests never access the network."""
    from plaid.storage.common import reader as reader_mod

    def _fake(*_args, **_kwargs):
        return ({}, variable_schema, constant_schema, {})

    monkeypatch.setattr(reader_mod, "load_metadata_from_disk", _fake, raising=False)
    monkeypatch.setattr(reader_mod, "load_metadata_from_hub", _fake, raising=False)
    monkeypatch.setattr(reader_mod, "load_infos_from_disk", lambda *_a, **_k: None)
    monkeypatch.setattr(reader_mod, "load_infos_from_hub", lambda *_a, **_k: None)


class _FeatureAwareConverter:
    """Converter recording the feature list handed to ``to_plaid``."""

    def __init__(
        self,
        samples_by_index: dict[int, object],
        *,
        constant_features: set[str] | None = None,
        variable_features: set[str] | None = None,
    ) -> None:
        self._samples = samples_by_index
        self.constant_features = constant_features or set()
        self.variable_features = variable_features or set()
        self.last_features: list[str] | None = None

    def to_plaid(self, dataset, index: int, features=None):  # noqa: ARG002
        self.last_features = list(features) if features is not None else None
        return self._samples[index]


def test_list_available_features_only_exposes_field_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    variable = {
        "Base_2_2/Zone/VertexFields/pressure": None,
        "Base_2_2/Zone/GridCoordinates/CoordinateX": None,
    }
    constant = {
        "train": {
            "Base_2_2/Zone/VertexFields/sdf": None,
            "Base_2_2/Zone/VertexFields/sdf_times": None,
            "Base_2_2/Zone/VertexFields/GridLocation": None,
            "Global/angle_in": None,
        }
    }
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    fields = service.list_available_features("ds")
    assert "Base_2_2/Zone/VertexFields/pressure" in fields
    assert "Base_2_2/Zone/VertexFields/sdf" in fields
    # Coordinates, time bookkeeping, GridLocation metadata and scalars
    # must not appear in the user-facing feature list.
    assert "Base_2_2/Zone/GridCoordinates/CoordinateX" not in fields
    assert "Base_2_2/Zone/VertexFields/sdf_times" not in fields
    assert "Base_2_2/Zone/VertexFields/GridLocation" not in fields
    assert "Global/angle_in" not in fields


def test_feature_catalogue_helpers_expose_bases_paths_and_globals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata-only helpers should stay fast and avoid sample decoding."""
    _make_dataset_dir(tmp_path, "ds")
    variable = {
        "Base_2_2/Zone/VertexFields/pressure": None,
        "Base_2_2_times/Zone/VertexFields/pressure_times": None,
        "Base_3_3/Zone/VertexFields/temperature": None,
        "Global/lift": None,
    }
    constant = {
        "train": {
            "": None,
            "Base_2_2/Zone/ZoneType": None,
            "Base_3_3/Zone/ZoneType": None,
            "Base_2_2/Zone/GridCoordinates/CoordinateX": None,
            "Base_2_2_times/Zone/GridCoordinates/CoordinateX": None,
            "Global_times/lift": None,
            "Global": None,
            "Global_times": None,
        }
    }
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))

    assert service.list_available_bases("ds") == ["Base_2_2", "Base_3_3"]
    assert service.list_base_paths("ds", "Base_2_2") == [
        "Base_2_2/Zone/GridCoordinates/CoordinateX",
        "Base_2_2/Zone/VertexFields/pressure",
        "Base_2_2/Zone/ZoneType",
        "Base_2_2_times/Zone/GridCoordinates/CoordinateX",
        "Base_2_2_times/Zone/VertexFields/pressure_times",
    ]
    assert service.list_globals_paths("ds") == ["Global/lift", "Global_times/lift"]


def test_feature_catalogue_helpers_discover_cgns_bases_from_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CGNS datasets expose bases even though they have no metadata schema."""
    import types

    _make_dataset_dir(tmp_path, "ds")
    zone_type = ["ZoneType", None, [], "ZoneType_t"]
    tree = [
        "CGNSTree",
        None,
        [
            ["Base_2_3", None, [["Zone", None, [zone_type], "Zone_t"]], "CGNSBase_t"],
            ["Global", None, [["lift", None, [], "DataArray_t"]], "CGNSBase_t"],
        ],
        "CGNSTree_t",
    ]
    sample = types.SimpleNamespace(data={0.0: tree})
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: sample})},
            )
        },
    )
    from plaid.storage.common import reader as reader_mod

    infos = types.SimpleNamespace(storage_backend="cgns")
    monkeypatch.setattr(reader_mod, "load_infos_from_disk", lambda *_args: infos)

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert service.list_available_bases("ds") == ["Base_2_3"]
    assert service.list_base_paths("ds", "Base_2_3") == [
        "Base_2_3/Zone",
        "Base_2_3/Zone/ZoneType",
    ]
    assert service.list_globals_paths("ds") == ["Global/lift"]


def test_cgns_catalogue_ignores_empty_and_invalid_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed split must not prevent discovery for the dataset."""
    import types

    _make_dataset_dir(tmp_path, "ds")
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"empty": _FakeDataset(), "broken": _FakeDataset(range(1))},
                {"empty": _FakeConverter({}), "broken": _FakeConverter({})},
            )
        },
    )
    from plaid.storage.common import reader as reader_mod

    infos = types.SimpleNamespace(storage_backend="cgns")
    monkeypatch.setattr(reader_mod, "load_infos_from_disk", lambda *_args: infos)

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))

    assert service.list_available_bases("ds") == []
    assert service.list_base_paths("ds", "Base_2_3") == []


def test_set_features_rejects_unknown_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    _install_fake_metadata(
        monkeypatch,
        variable_schema={"Base_2_2/Zone/VertexFields/pressure": None},
        constant_schema={"train": {}},
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    with pytest.raises(ValueError):
        service.set_features("ds", ["not/a/feature"])


def test_load_sample_forwards_selected_features_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk path: ``to_plaid`` receives the filtered feature list."""
    _make_dataset_dir(tmp_path, "ds")
    variable = {"Base_2_2/Zone/VertexFields/pressure": None}
    constant = {
        "train": {
            "Base": None,
            "Base_2_2/Zone": None,
            "Base_2_2/Zone/VertexFields": None,
        }
    }
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )
    target = object()
    dataset_dict = {"train": _FakeDataset(range(1))}
    converter = _FeatureAwareConverter(
        {0: target},
        constant_features=set(constant["train"].keys()),
        variable_features=set(variable.keys()),
    )
    converter_dict = {"train": converter}
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.set_features("ds", ["Base_2_2/Zone/VertexFields/pressure"])
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    assert service.load_sample(ref) is target
    # The user-selected field is forwarded, but the split's constant
    # features (mesh supports + globals) are always appended so the
    # rendered sample keeps its scalars/globals on top of the
    # user-selected variable fields.
    assert converter.last_features is not None
    assert "Base_2_2/Zone/VertexFields/pressure" in converter.last_features
    for path in constant["train"]:
        assert path in converter.last_features


def test_load_sample_without_filter_does_not_forward_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    target = object()
    dataset_dict = {"train": _FakeDataset(range(1))}
    converter = _FeatureAwareConverter({0: target})
    converter_dict = {"train": converter}
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    assert service.load_sample(ref) is target
    assert converter.last_features is None


def test_streaming_open_expands_features_via_cgns_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streaming path: ``init_streaming_from_hub`` receives the expanded list.

    The expansion is delegated to
    ``plaid.utils.cgns_helper.update_features_for_CGNS_compatibility``;
    we patch that helper to a deterministic stub and assert the service
    hands the stub's output through.
    """
    repo_id = "org/stream_filter"
    variable = {"Base_2_2/Zone/VertexFields/pressure": None}
    constant = {"train": {"Base": None, "Base_2_2/Zone": None}}
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )

    captured: dict[str, object] = {}

    def _fake_init_streaming_from_hub(_repo, features=None):
        captured["features"] = features
        return (
            {"train": _FakeDataset(range(1))},
            {"train": _FakeConverter({0: object()})},
        )

    import plaid.storage as storage

    monkeypatch.setattr(
        storage,
        "init_streaming_from_hub",
        _fake_init_streaming_from_hub,
        raising=False,
    )

    from plaid.utils import cgns_helper

    def _fake_expand(features, _constant, _variable):
        # Deterministic: append a sentinel so we can verify that the
        # service actually routes through the helper instead of
        # forwarding the raw user selection.
        return sorted(set(features) | {"__expanded__"})

    monkeypatch.setattr(
        cgns_helper,
        "update_features_for_CGNS_compatibility",
        _fake_expand,
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    service.set_features(repo_id, ["Base_2_2/Zone/VertexFields/pressure"])
    service.list_samples(repo_id)  # triggers ``_open``
    assert captured["features"] == [
        "Base_2_2/Zone/VertexFields/pressure",
        "__expanded__",
    ]


def test_streaming_open_empty_filter_keeps_geometry_but_drops_globals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty streaming selection should not be treated as unfiltered.

    The service must pass geometry/support constants to the streaming
    loader, while excluding ``Global`` paths controlled by the dedicated
    Globals toggle.
    """
    repo_id = "org/stream_geometry_only"
    variable = {"Base_2_2/Zone/VertexFields/pressure": None}
    constant = {
        "train": {
            "Base_2_2/Zone": None,
            "Base_2_2/Zone/GridCoordinates/CoordinateX": None,
            "Global/lift": None,
            "Global_times/lift": None,
        }
    }
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )
    captured: dict[str, object] = {}

    def _fake_init_streaming_from_hub(_repo, features=None):
        captured["features"] = features
        return (
            {"train": _FakeDataset(range(1))},
            {"train": _FakeConverter({0: object()})},
        )

    import plaid.storage as storage

    monkeypatch.setattr(
        storage,
        "init_streaming_from_hub",
        _fake_init_streaming_from_hub,
        raising=False,
    )

    from plaid.utils import cgns_helper

    monkeypatch.setattr(
        cgns_helper,
        "update_features_for_CGNS_compatibility",
        lambda features, _constant, _variable: sorted(features),
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    service.set_features(repo_id, [])
    service.list_samples(repo_id)

    assert captured["features"] == [
        "Base_2_2/Zone",
        "Base_2_2/Zone/GridCoordinates/CoordinateX",
    ]


def test_streaming_hf_requests_only_parquet_columns_on_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hub constants must not be requested as Parquet columns on Next."""
    from types import SimpleNamespace

    import pyarrow as pa

    import plaid.storage as storage
    from plaid.storage.common import reader as reader_mod

    repo_id = "org/force_asr"
    base = "Base_2_2"
    zone = f"{base}/Zone"
    coordinate = f"{zone}/GridCoordinates/CoordinateX"
    constant = {
        "train": {
            base: None,
            f"{base}_times": None,
            zone: None,
            f"{zone}_times": None,
            f"{zone}/ZoneType": None,
            f"{zone}/ZoneType_times": None,
            f"{zone}/GridCoordinates": None,
            f"{zone}/GridCoordinates_times": None,
            f"{zone}/VertexFields": None,
            f"{zone}/VertexFields_times": None,
        }
    }
    variable = {coordinate: None, f"{coordinate}_times": None}
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )
    monkeypatch.setattr(
        reader_mod,
        "load_infos_from_hub",
        lambda _repo: SimpleNamespace(storage_backend="hf_datasets"),
    )
    requested: list[str] = []

    def fake_init(_repo: str, features=None):
        requested[:] = features or []

        def rows():
            missing = set(requested) - set(variable)
            if missing:
                raise pa.ArrowInvalid(f"No match for FieldRef.Name({min(missing)})")
            yield {coordinate: [0.0]}

        return {"train": rows()}, {"train": object()}

    monkeypatch.setattr(storage, "init_streaming_from_hub", fake_init)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    service.set_features(repo_id, [coordinate])

    service.advance_stream_cursor(repo_id, "train")

    assert requested == sorted(variable)


def test_set_features_invalidates_store_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing the feature selection must force a reload of the dataset."""
    _make_dataset_dir(tmp_path, "ds")
    variable = {"Base_2_2/Zone/VertexFields/pressure": None}
    _install_fake_metadata(
        monkeypatch,
        variable_schema=variable,
        constant_schema={"train": {}},
    )
    dataset_dict = {"train": _FakeDataset(range(1))}
    converter = _FeatureAwareConverter(
        {0: object()},
        variable_features=set(variable.keys()),
    )
    _install_fake_init_from_disk(
        monkeypatch, {"ds": (dataset_dict, {"train": converter})}
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.list_samples("ds")  # populates cache
    assert "ds" in service._store_cache
    service.set_features("ds", ["Base_2_2/Zone/VertexFields/pressure"])
    assert "ds" not in service._store_cache


def test_get_and_clear_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    _install_fake_metadata(
        monkeypatch,
        variable_schema={"Base_2_2/Zone/VertexFields/pressure": None},
        constant_schema={"train": {}},
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert service.get_features("ds") is None
    assert service.set_features("ds", None) is None
    assert service.get_features("ds") is None


class _CountingConverter:
    """Converter recording the number of ``to_plaid`` decode calls."""

    def __init__(self, samples_by_index: dict[int, object]) -> None:
        self._samples = samples_by_index
        self.calls = 0

    def to_plaid(self, dataset, index: int):  # noqa: ARG002 - interface match
        self.calls += 1
        # Return a fresh object each call so a test that wants to detect
        # a re-decode by identity can do so reliably.
        return self._samples.setdefault(index, object())


def test_load_sample_caches_decoded_sample_for_repeated_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated ``load_sample`` calls for the same ref must hit the cache."""
    _make_dataset_dir(tmp_path, "ds")
    converter = _CountingConverter({0: object(), 1: object()})
    dataset_dict = {"train": _FakeDataset(range(2))}
    _install_fake_init_from_disk(
        monkeypatch, {"ds": (dataset_dict, {"train": converter})}
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    first = service.load_sample(ref)
    second = service.load_sample(ref)
    third = service.load_sample(ref)
    # Single underlying decode despite three calls.
    assert converter.calls == 1
    assert first is second is third


def test_load_sample_cache_evicts_beyond_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LRU is bounded: the oldest entry is dropped when capacity is exceeded."""
    _make_dataset_dir(tmp_path, "ds")
    converter = _CountingConverter({})
    dataset_dict = {"train": _FakeDataset(range(3))}
    _install_fake_init_from_disk(
        monkeypatch, {"ds": (dataset_dict, {"train": converter})}
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    # Default capacity is 2: filling positions 0, 1, 2 evicts 0.
    refs = [
        SampleRef(dataset_id="ds", split="train", sample_id=str(i)) for i in range(3)
    ]
    for ref in refs:
        service.load_sample(ref)
    assert converter.calls == 3
    # ``refs[0]`` was evicted: re-loading it triggers a fresh decode.
    service.load_sample(refs[0])
    assert converter.calls == 4
    # ``refs[2]`` is still cached: no extra decode.
    service.load_sample(refs[2])
    assert converter.calls == 4


def test_load_sample_cache_invalidated_on_set_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing the feature filter must drop cached decodes for that dataset."""
    _make_dataset_dir(tmp_path, "ds")
    variable = {"Base_2_2/Zone/VertexFields/pressure": None}
    _install_fake_metadata(
        monkeypatch,
        variable_schema=variable,
        constant_schema={"train": {}},
    )
    converter = _FeatureAwareConverter(
        {0: object()},
        variable_features=set(variable.keys()),
    )
    dataset_dict = {"train": _FakeDataset(range(1))}
    _install_fake_init_from_disk(
        monkeypatch, {"ds": (dataset_dict, {"train": converter})}
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    service.load_sample(ref)
    # Cache populated under the "no filter" key.
    assert len(service._sample_cache) == 1
    service.set_features("ds", ["Base_2_2/Zone/VertexFields/pressure"])
    assert len(service._sample_cache) == 0


def test_split_feature_keys_falls_back_to_dataset_union(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    _install_fake_metadata(
        monkeypatch,
        variable_schema={"var": None},
        constant_schema={"train": {"const": None}},
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert service._split_feature_keys("ds", "train") == {"var", "const"}
    assert service._split_feature_keys("ds", "missing") == {"var", "const"}


def test_open_raises_for_empty_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    _install_fake_init_from_disk(monkeypatch, {"ds": ({}, {})})
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    with pytest.raises(RuntimeError, match="empty"):
        service.list_samples("ds")


def test_open_hub_feature_keyerror_falls_back_unfiltered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "org/fallback"
    _install_fake_metadata(
        monkeypatch,
        variable_schema={"Base_2_2/Zone/VertexFields/pressure": None},
        constant_schema={"train": {"Base_2_2": None, "Base_2_2/Zone": None}},
    )
    calls: list[object] = []

    def fake_init(_repo: str, features=None):
        calls.append(features)
        if features is not None:
            raise KeyError("missing")
        return {"train": _FakeDataset(range(1))}, {
            "train": _FakeConverter({0: object()})
        }

    import plaid.storage as storage

    monkeypatch.setattr(storage, "init_streaming_from_hub", fake_init, raising=False)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    service.set_features(repo_id, ["Base_2_2/Zone/VertexFields/pressure"])
    service.list_samples(repo_id)
    assert calls[0] is not None
    assert calls[-1] is None


def test_load_sample_default_split_fallback_and_missing_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    target = object()
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"only": _FakeDataset(range(1))},
                {"only": _FakeConverter({0: target})},
            )
        },
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert service.load_sample(SampleRef("ds", "missing", "0")) is target

    _make_dataset_dir(tmp_path, "ds2")
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"only": _FakeDataset(range(1))},
                {"only": _FakeConverter({0: target})},
            ),
            "ds2": (
                {"a": _FakeDataset(range(1)), "b": _FakeDataset(range(1))},
                {
                    "a": _FakeConverter({0: object()}),
                    "b": _FakeConverter({0: object()}),
                },
            ),
        },
    )
    service2 = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    with pytest.raises(KeyError):
        service2.load_sample(SampleRef("ds2", "missing", "0"))


def test_load_sample_empty_augmented_falls_back_unfiltered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    _install_fake_metadata(
        monkeypatch,
        variable_schema={"Base_2_2/Zone/VertexFields/pressure": None},
        constant_schema={"train": {}},
    )
    target = object()
    dataset_dict = {"train": _FakeDataset(range(1))}
    converter = _FeatureAwareConverter({0: target})
    _install_fake_init_from_disk(
        monkeypatch, {"ds": (dataset_dict, {"train": converter})}
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.set_features("ds", ["Base_2_2/Zone/VertexFields/pressure"])
    assert service.load_sample(SampleRef("ds", "train", "0")) is target
    assert converter.last_features is None


class _SummarySample:
    def __init__(self, report: str = "warning") -> None:

        self.data = {}
        self._report = report

    def get_all_time_values(self):
        return [2, 1]

    def get_scalar_names(self):
        return ["s"]

    def get_scalar(self, _name: str):
        return 3

    def get_global_names(self, **_kwargs):
        return ["IterationValues", "TimeValues", "g", "bad"]

    def get_global(self, name: str, **_kwargs):
        if name == "bad":
            raise RuntimeError("skip")
        return 4

    def check_completeness(self):
        return self._report


def test_summary_time_globals_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")
    sample = _SummarySample()
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: sample})},
            )
        },
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef("ds", "train", "0")
    summary = service.get_sample_summary(ref)
    assert summary.globals == {"s": "3"}
    assert service.list_time_values(ref) == [1.0, 2.0]
    assert service.describe_globals(ref) == [
        {"name": "g", "shape": [], "dtype": "int", "preview": "4"}
    ]
    validation = service.get_sample_validation(ref)
    assert validation.ok is True
    assert validation.warnings == ["warning"]


def test_describe_globals_all_times_indexes_each_timestep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``describe_globals_all_times`` must build a per-time snapshot.

    The trame server feeds this snapshot into the playback loop so the
    "Globals" panel can be refreshed on each frame without re-decoding
    the sample. The service contract is therefore:

    1. A single underlying ``load_sample`` is performed.
    2. The returned ``static`` listing matches what
       ``describe_globals(ref)`` returns with ``time=None``.
    3. ``by_time`` exposes a deterministic ``{float: [...]}`` mapping
       keyed on every value reported by ``sample.get_all_time_values``.
    4. ``IterationValues`` / ``TimeValues`` bookkeeping arrays are
       filtered out at every timestep.
    """

    _make_dataset_dir(tmp_path, "ds")

    class _TimeAwareSample:
        def __init__(self) -> None:
            self.data = {}
            self.calls: list[float | None] = []

        def get_all_time_values(self):
            return [1.0, 2.0]

        # CGNS bookkeeping arrays must be filtered out by the service
        # at every requested time, just like the time-less path.
        def get_global_names(self, *, time=None):
            self.calls.append(time)
            return ["IterationValues", "pressure"]

        def get_global(self, name: str, *, time=None):
            if name == "pressure":
                return 10.0 if time == 1.0 else (20.0 if time == 2.0 else 0.0)
            return [int(time or 0)]

    sample = _TimeAwareSample()
    converter = _CountingConverter({0: sample})
    dataset_dict = {"train": _FakeDataset(range(1))}
    _install_fake_init_from_disk(
        monkeypatch, {"ds": (dataset_dict, {"train": converter})}
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    static, by_time = service.describe_globals_all_times(ref)

    assert converter.calls == 1, "must decode the sample only once"
    assert {entry["name"] for entry in static} == {"pressure"}
    assert set(by_time.keys()) == {1.0, 2.0}
    for entries in by_time.values():
        assert "IterationValues" not in {e["name"] for e in entries}
    # ``_array_preview`` defers to ``numpy.array2string`` which drops the
    # trailing zero on 0-d float arrays ("10." rather than "10.0").
    assert by_time[1.0][0]["preview"].startswith("10")
    assert by_time[2.0][0]["preview"].startswith("20")

    # The convenience wrapper must agree with the snapshot at each time.
    assert service.describe_globals(ref, time=1.0) == by_time[1.0]
    assert service.describe_globals(ref, time=2.0) == by_time[2.0]
    assert service.describe_globals(ref) == static


def test_describe_globals_all_times_empty_when_no_time_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Static (time-less) samples produce an empty ``by_time`` mapping."""
    _make_dataset_dir(tmp_path, "ds")
    sample = _SummarySample()
    sample.get_all_time_values = list
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: sample})},
            )
        },
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    static, by_time = service.describe_globals_all_times(ref)
    assert by_time == {}
    # ``static`` is the time-less describe_globals result.
    assert static == service.describe_globals(ref)


def test_describe_globals_all_times_ignores_time_lookup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken time-axis lookup should still return static globals."""
    _make_dataset_dir(tmp_path, "ds")
    sample = _SummarySample()
    sample.get_all_time_values = lambda: (_ for _ in ()).throw(
        RuntimeError("bad times")
    )
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: sample})},
            )
        },
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")

    static, by_time = service.describe_globals_all_times(ref)

    assert static == [{"name": "g", "shape": [], "dtype": "int", "preview": "4"}]
    assert by_time == {}


def test_time_globals_and_validation_error_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_dataset_dir(tmp_path, "ds")

    class BadTimes(_SummarySample):
        def __init__(self):
            super().__init__("error: bad")
            self.get_all_time_values = lambda: (_ for _ in ()).throw(
                RuntimeError("bad")
            )

        def get_global_names(self, **_kwargs):
            raise TypeError

        def get_global(self, _name: str, **_kwargs):
            raise TypeError

    sample = BadTimes()
    sample.get_global_names = lambda: ["g"]
    sample.get_global = lambda _name: 5
    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: sample})},
            )
        },
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    ref = SampleRef("ds", "train", "0")
    assert service.list_time_values(ref) == []
    assert service.describe_globals(ref, time=1.0)[0]["name"] == "g"
    assert service.get_sample_validation(ref).errors == ["error: bad"]

    class RaisingService(PlaidDatasetService):
        def load_sample(self, ref):  # noqa: ARG002
            raise RuntimeError("load")

    assert RaisingService(ViewerConfig()).get_sample_validation(ref).ok is False

    class BadCheck(_SummarySample):
        def check_completeness(self):
            raise RuntimeError("check")

    _install_fake_init_from_disk(
        monkeypatch,
        {
            "ds": (
                {"train": _FakeDataset(range(1))},
                {"train": _FakeConverter({0: BadCheck()})},
            )
        },
    )
    assert (
        PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
        .get_sample_validation(ref)
        .ok
        is False
    )


def test_dataset_dir_and_infos_helpers(tmp_path: Path) -> None:
    service = PlaidDatasetService(ViewerConfig())
    with pytest.raises(FileNotFoundError):
        service._dataset_dir("ds")
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    with pytest.raises(FileNotFoundError):
        service._dataset_dir("missing")
    base = _make_dataset_dir(tmp_path, "ds")
    assert PlaidDatasetService._load_infos(base) is None
    (base / "infos.json").write_text("bad")
    assert PlaidDatasetService._load_infos(base) is None
    (base / "infos.json").write_text('{"a": 1}')
    assert PlaidDatasetService._load_infos(base) == {"a": 1}
    (base / "infos.json").unlink()
    (base / "infos.yaml").write_text("a: 2")
    assert PlaidDatasetService._load_infos(base) == {"a": 2}
    (base / "infos.yaml").write_text("a: [")
    assert PlaidDatasetService._load_infos(base) is None


@pytest.mark.parametrize("dataset_id", ["", ".", "..", "../out", "root/../../out"])
def test_dataset_ids_cannot_leave_the_root(tmp_path: Path, dataset_id: str) -> None:
    root = tmp_path / "root"
    _make_dataset_dir(root, "root")
    _make_dataset_dir(tmp_path, "out")
    service = PlaidDatasetService(ViewerConfig(datasets_root=root))
    for bad_id in (dataset_id, str(tmp_path / "out")):
        with pytest.raises(ValueError, match="Invalid dataset id"):
            service.get_dataset(bad_id)
        with pytest.raises(ValueError, match="Invalid dataset id"):
            service.list_samples(bad_id)
        with pytest.raises(ValueError, match="Invalid dataset id"):
            service.list_available_features(bad_id)


def test_linked_datasets_remain_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link placed in the root by its owner is a regular dataset."""
    root = tmp_path / "root"
    root.mkdir()
    target = _make_dataset_dir(tmp_path, "elsewhere")
    try:
        (root / "linked").symlink_to(target, target_is_directory=True)
    except OSError:  # pragma: no cover - Windows without link privilege
        pytest.skip("symbolic links are not available")
    split = {"train": _FakeDataset(range(2))}
    _install_fake_init_from_disk(
        monkeypatch, {"linked": (split, {"train": _FakeConverter({})})}
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=root))
    assert [d.dataset_id for d in service.list_datasets()] == ["linked"]
    assert service.get_dataset("linked").splits == {"train": 2}


def test_pinned_dataset_is_the_only_one_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {}
    for name in ("first", "second"):
        _make_dataset_dir(tmp_path, name)
        payload[name] = (
            {"train": _FakeDataset(range(1))},
            {"train": _FakeConverter({0: name})},
        )
    _install_fake_init_from_disk(monkeypatch, payload)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.list_samples("second")  # Already cached when the pin is set.
    service.pin_dataset("first")
    assert service.load_sample(SampleRef("first", "train", "0")) == "first"
    with pytest.raises(PermissionError):
        service.load_sample(SampleRef("second", "train", "0"))
    with pytest.raises(PermissionError):
        service.list_available_features("second")


def test_load_infos_handles_read_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _make_dataset_dir(tmp_path, "ds")
    (base / "infos.json").write_text('{"a": 1}')

    original_read_text = Path.read_text

    def broken_read_text(self: Path, *args, **kwargs):
        if self.name == "infos.json":
            raise OSError("boom")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", broken_read_text)
    assert PlaidDatasetService._load_infos(base) is None


def test_time_keys_describe_tree_empty_and_cached_service(tmp_path: Path) -> None:
    import types

    from CGNS.PAT import cgnskeywords as CK

    sample = types.SimpleNamespace(features=types.SimpleNamespace(data={}))
    assert PlaidDatasetService._time_keys(sample) == []
    assert PlaidDatasetService._describe_tree(sample, []) == (
        {},
        {},
        {},
    ) or PlaidDatasetService._describe_tree(sample, []) == ([], {}, {})

    visual_base = [
        "Base",
        None,
        [
            [
                "Zone",
                None,
                [
                    [
                        "FlowSolution",
                        None,
                        [["Pressure", None, [], CK.DataArray_ts]],
                        CK.FlowSolution_ts,
                    ]
                ],
                CK.Zone_ts,
            ]
        ],
        CK.CGNSBase_ts,
    ]
    tree = ["CGNSTree", None, [visual_base], "CGNSTree_t"]
    sample = types.SimpleNamespace(data={0.0: tree})
    assert PlaidDatasetService._describe_tree(sample, [0.0]) == (
        ["Base"],
        {"Base": ["Zone"]},
        {"Base": ["Pressure"]},
    )
    _cached_service.cache_clear()
    assert _cached_service(str(tmp_path)) is _cached_service(str(tmp_path))


def test_load_sample_auto_advances_cursor_on_first_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calling ``load_sample`` with a cursor ref before any advance acts
    like "give me the first sample".
    """
    from plaid.viewer.models import SampleRef

    repo_id = "org/stream"
    records, mapping = _install_fake_streaming_dataset(monkeypatch, repo_id)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    service.add_hub_dataset(repo_id)
    ref = SampleRef(dataset_id=repo_id, split="train", sample_id="cursor")
    sample = service.load_sample(ref)
    assert sample is mapping[records[0]]
    assert service.stream_cursor_position(repo_id, "train") == 0


class _KeyErrorOnFilteredConverter:
    """Converter whose filtered ``to_plaid`` path raises like PLAID does.

    Mirrors the real failure mode: the converter declares
    ``constant_features`` containing a path that its backing store
    cannot materialise, so passing ``features=sorted(constant_features)``
    triggers ``KeyError("Missing features in …")`` deep inside PLAID.
    The service must degrade gracefully and fall back to an unfiltered
    load instead of letting the error surface to the user.
    """

    def __init__(
        self,
        samples_by_index: dict[int, object],
        *,
        constant_features: set[str],
        variable_features: set[str] | None = None,
    ) -> None:
        self._samples = samples_by_index
        self.constant_features = constant_features
        self.variable_features = variable_features or set()
        self.unfiltered_calls = 0

    def to_plaid(self, dataset, index: int, features=None):  # noqa: ARG002
        if features is not None:
            raise KeyError("Missing features in dataset/converter: ['bogus']")
        self.unfiltered_calls += 1
        return self._samples[index]


def test_load_sample_falls_back_when_empty_filter_triggers_missing_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clearing the selection on a split whose ``constant_features`` trip
    the CGNS expander should not raise ``Missing features``.

    Reproduces the viewer bug where, on a split that shares none of the
    user-selected fields, the "geometry-only" fallback in
    :meth:`PlaidDatasetService.load_sample` used to hand the split's
    ``constant_features`` straight to ``Converter.to_plaid`` and crash
    with ``KeyError("Missing features in …")``. The service must now
    degrade to an unfiltered load so the user still sees the mesh.
    """
    _make_dataset_dir(tmp_path, "ds")
    variable = {"Base_2_2/Zone/VertexFields/pressure": None}
    constant = {"train": {"Base": None, "Base_2_2/Zone": None}}
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )
    target = object()
    dataset_dict = {"train": _FakeDataset(range(1))}
    converter = _KeyErrorOnFilteredConverter(
        {0: target},
        constant_features=set(constant["train"].keys()),
        variable_features=set(),  # split has no variable features at all
    )
    converter_dict = {"train": converter}
    _install_fake_init_from_disk(monkeypatch, {"ds": (dataset_dict, converter_dict)})

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    # Emulate the UI: the user selected a field that exists elsewhere in
    # the dataset metadata but not in this split.
    service.set_features("ds", ["Base_2_2/Zone/VertexFields/pressure"])
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")

    assert service.load_sample(ref) is target
    assert converter.unfiltered_calls == 1


def test_load_sample_does_not_reinject_deselected_constant_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user-visible *field* declared as a split constant must not be
    silently re-added to the request when the user deselects it.

    In PLAID, ``constant_features`` can hold genuine field paths (a
    field whose values happen to be constant across the split's
    samples, e.g. a signed-distance field precomputed offline). Those
    fields appear in the UI feature list and are toggleable. An
    earlier fix for the "Missing features" crash blindly re-injected
    every split constant on top of the user's selection, which
    defeated the filter: deselecting ``sdf`` still loaded ``sdf``.

    The service must only re-inject CGNS bookkeeping paths
    (coordinates, connectivities, ...), not user-visible fields.
    """
    _make_dataset_dir(tmp_path, "ds")
    variable = {"Base_2_2/Zone/VertexFields/pressure": None}
    constant = {
        "train": {
            # User-visible field -> must drop when deselected.
            "Base_2_2/Zone/VertexFields/sdf": None,
            # Time-series bookkeeping for ``sdf`` -> must drop with it.
            "Base_2_2/Zone/VertexFields/sdf_times": None,
            # CGNS bookkeeping -> must always be kept.
            "Base_2_2": None,
            "Base_2_2/Zone": None,
            "Base_2_2/Zone/GridCoordinates/CoordinateX": None,
        }
    }
    _install_fake_metadata(
        monkeypatch, variable_schema=variable, constant_schema=constant
    )
    target = object()
    dataset_dict = {"train": _FakeDataset(range(1))}
    converter = _FeatureAwareConverter(
        {0: target},
        constant_features=set(constant["train"].keys()),
        variable_features=set(variable.keys()),
    )
    _install_fake_init_from_disk(
        monkeypatch, {"ds": (dataset_dict, {"train": converter})}
    )

    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    # User clears the selection -> load only the geometry.
    service.set_features("ds", [])
    ref = SampleRef(dataset_id="ds", split="train", sample_id="0")
    assert service.load_sample(ref) is target
    # Bookkeeping paths are preserved so the renderer can draw the mesh...
    assert converter.last_features is not None
    assert "Base_2_2/Zone/GridCoordinates/CoordinateX" in converter.last_features
    # ... but the deselected user-visible field must NOT be re-injected,
    # and its ``_times`` bookkeeping path must follow the same fate.
    assert "Base_2_2/Zone/VertexFields/sdf" not in converter.last_features
    assert "Base_2_2/Zone/VertexFields/sdf_times" not in converter.last_features
    assert "Base_2_2/Zone/VertexFields/pressure" not in converter.last_features


@pytest.mark.parametrize("backend", ["hf_datasets", "zarr"])
def test_extract_globals_without_time_selector_preserves_raw_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """The default API retains full arrays, time companions and constants."""
    from types import SimpleNamespace

    import numpy as np

    _make_dataset_dir(tmp_path, "ds")
    history = np.array([1.0, 9.0])
    times = np.array([0.0, 0.0, 1.0, 5.0, 1.0, 2.0])
    constant = np.frombuffer(b"case-a", dtype="|S1")
    constant_times = np.array([0.0, 0.0, -1.0])
    raw = {"Global/a": history, "Global/a_times": times, "Global/missing": None}
    requests = []

    def read_variables(_dataset, index, *, features):
        requests.append((index, list(features)))
        return {feature: raw[feature] for feature in features}

    converter = _FakeConverter(
        {0: RuntimeError("unsliced extraction must not convert to Sample")},
        backend=backend,
        variable_features={*raw, "Field/large"},
        constant_features={"Global/case", "Global/case_times", "Mesh/coordinates"},
    )
    converter.backend_spec = SimpleNamespace(to_var_sample_dict=read_variables)
    converter.flat_cst = {
        "Global/case": constant,
        "Global/case_times": constant_times,
        "Mesh/coordinates": np.zeros((3, 10)),
    }
    _install_fake_init_from_disk(
        monkeypatch, {"ds": ({"train": _FakeDataset([0])}, {"train": converter})}
    )
    values = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path)).extract_globals(
        "ds"
    )["train"][0]["values"]
    assert set(values) == {*raw, "Global/case", "Global/case_times"}
    np.testing.assert_array_equal(values["Global/a"], history)
    np.testing.assert_array_equal(values["Global/a_times"], times)
    np.testing.assert_array_equal(values["Global/case"], constant)
    np.testing.assert_array_equal(values["Global/case_times"], constant_times)
    assert values["Global/missing"] is None
    assert requests == [(0, ["Global/a", "Global/a_times", "Global/missing"])]
    assert converter.feature_requests == []


@pytest.mark.parametrize("backend", ["zarr", "hf_datasets"])
def test_extract_globals_with_accented_text(tmp_path: Path, backend: str) -> None:
    """Text is stored as UTF-8 by ``zarr`` and ``hf_datasets``."""
    import numpy as np

    from plaid.storage import save_to_disk
    from plaid.viewer.global_plots import iter_globals_csv

    texts = ["été".encode(), b"hiver"]

    def constructor(index):
        sample = Sample()
        sample.add_global("season", np.frombuffer(texts[index], dtype="S1"))
        return sample

    save_to_disk(tmp_path / "ds", constructor, {"train": [0, 1]}, backend=backend)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    records = service.extract_globals("ds", time_step="first")
    actual = [record["values"]["Global/season"] for record in records["train"]]
    assert [value.tobytes() for value in actual] == texts
    assert "été" in b"".join(iter_globals_csv(records)).decode("utf-8")


def _mesh_sample(index: int, bases: dict[str, tuple[float, ...]]) -> Sample:
    """Return a sample with a square, a field and a Global per base and time.

    Args:
        index: Shifts the values.
        bases: Times of each base that has a mesh.
    """
    import numpy as np

    sample = Sample()
    for base, times in bases.items():
        for time in times:
            sample.init_base(2, 2, base, time=time)
            sample.init_zone(np.array([[4, 1, 0]]), base=base, time=time)
            square = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]]) + index
            sample.set_nodes(square, base=base, time=time)
            sample.add_field("p", np.arange(4.0) + index + time, base=base, time=time)
            sample.add_global("load", index + time, time=time)
    return sample


@pytest.mark.parametrize("backend", ["cgns", "zarr", "hf_datasets"])
def test_bases_with_a_mesh_are_offered_whatever_their_name(
    tmp_path: Path, backend: str
) -> None:
    """Bases without zones and storage paths are not bases to display."""
    from plaid.storage import save_to_disk

    def constructor(index: int) -> Sample:
        sample = _mesh_sample(index, {"Fluid": (0.0, 1.0), "Base_2_2": (0.0, 1.0)})
        sample.init_base(1, 1, "Tables", time=0.0)
        return sample

    save_to_disk(tmp_path / "ds", constructor, {"train": [0, 1]}, backend=backend)
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert service.list_available_bases("ds") == ["Base_2_2", "Fluid"]
    assert "Global/load" in service.list_globals_paths("ds")
    assert service.list_available_features("ds") == [
        "Base_2_2/Zone/VertexFields/p",
        "Fluid/Zone/VertexFields/p",
    ]


def test_cgns_bases_of_every_time_are_offered(tmp_path: Path) -> None:
    """A user base may end with ``_times``, or exist only at a later time."""
    from plaid.storage import save_to_disk

    bases = {"Fluid": (0.0, 1.0), "Fluid_times": (0.0,), "Late": (1.0,)}
    save_to_disk(
        tmp_path / "ds",
        lambda index: _mesh_sample(index, bases),
        {"train": [0]},
        backend="cgns",
    )
    service = PlaidDatasetService(ViewerConfig(datasets_root=tmp_path))
    assert service.list_available_bases("ds") == list(bases)
