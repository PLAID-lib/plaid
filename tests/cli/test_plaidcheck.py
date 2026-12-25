"""Tests for the plaidcheck CLI and checker helpers."""

import json
import shutil
from pathlib import Path
from typing import Any

import CGNS.PAT.cgnslib as CGL
import numpy as np
import pytest

from plaid.cli import plaidcheck
from plaid.cli.plaidcheck import (
    CheckReport,
    _check_numeric_content,
    _check_problem_definition_first_sample_feature_keys,
    _check_problem_definition_sample_features,
    _is_branch_without_data,
    check_dataset,
    main,
)
from plaid.containers.sample import Sample
from plaid.infos import Infos
from plaid.problem_definition import ProblemDefinition
from plaid.storage import init_from_disk, save_to_disk

_REFERENCE_DATASETS = ("dataset_cgns", "dataset_hf")


def _infos(num_samples: dict[str, int], storage_backend: str = "zarr") -> Infos:
    return Infos(
        owner="owner",
        license="license",
        num_samples=num_samples,
        storage_backend=storage_backend,
    )


def _copy_reference_dataset(tmp_path: Path, name: str = "dataset_cgns") -> Path:
    """Copy a reference dataset (CGNS or HF) used by container tests.

    Args:
        tmp_path: Temporary pytest directory.
        name: Reference dataset directory name under ``tests/containers``.

    Returns:
        Path to the copied dataset root.
    """
    src = Path(__file__).resolve().parent.parent / "containers" / name
    dst = tmp_path / "dataset"
    shutil.copytree(src, dst)
    return dst


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_check_dataset_valid_reference(tmp_path: Path, dataset_name: str) -> None:
    """Reference dataset should pass with no errors."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)

    report = check_dataset(dataset_path)
    print(report)
    assert not report.has_errors()


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_check_dataset_missing_infos(tmp_path: Path, dataset_name: str) -> None:
    """Missing infos.yaml should be reported as an error."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)
    (dataset_path / "infos.yaml").unlink()

    report = check_dataset(dataset_path)

    assert report.has_errors()
    assert any(msg.code == "MISSING_PATH" for msg in report.messages)


def test_check_dataset_problem_definitions_is_a_file(tmp_path: Path) -> None:
    """A file named ``problem_definitions`` should be reported as an error."""
    dataset_path = _copy_reference_dataset(tmp_path)
    shutil.rmtree(dataset_path / "problem_definitions")
    (dataset_path / "problem_definitions").write_text("not a directory")

    report = check_dataset(dataset_path)

    assert [msg.code for msg in report.messages if msg.severity == "error"] == [
        "PB_DEF_READ_ERROR"
    ]


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_check_dataset_missing_required_layout_after_valid_infos(
    tmp_path: Path, dataset_name: str
) -> None:
    """Missing layout file (other than infos.yaml) should short-circuit checks."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)
    if dataset_name == "dataset_cgns":
        # CGNS backend only requires infos.yaml + data/.
        shutil.rmtree(dataset_path / "data")
    else:
        (dataset_path / "variable_schema.yaml").unlink()

    report = check_dataset(dataset_path)

    assert report.has_errors()
    assert any(msg.code == "MISSING_PATH" for msg in report.messages)
    # The early return on missing layout means we never reach init-related codes.
    assert not any(msg.code == "DATASET_INIT_ERROR" for msg in report.messages)


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_check_dataset_rejects_extra_infos_key(
    tmp_path: Path, dataset_name: str
) -> None:
    """Extra infos.yaml keys should be reported through infos validation."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)
    infos_path = dataset_path / "infos.yaml"
    original = infos_path.read_text(encoding="utf-8")
    infos_path.write_text(
        f"{original}\nplaid:\n  version: 0.1.13.dev36+g21db6656e.d20260302\n",
        encoding="utf-8",
    )

    report = check_dataset(dataset_path)

    assert report.has_errors()
    assert any(msg.code == "INFOS_READ_ERROR" for msg in report.messages)
    assert any("plaid" in msg.message for msg in report.messages)


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_check_dataset_num_samples_mismatch(tmp_path: Path, dataset_name: str) -> None:
    """Tampering with num_samples should raise split mismatch errors."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)
    infos_path = dataset_path / "infos.yaml"
    infos = Infos.from_path(infos_path)
    infos.num_samples["train"] = 1
    infos.save_to_file(infos_path)

    report = check_dataset(dataset_path)

    assert any(msg.code == "SPLIT_COUNT_MISMATCH" for msg in report.messages)


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_main_json_output_and_exit_code(
    tmp_path: Path, capsys, dataset_name: str
) -> None:
    """CLI should output JSON and return expected status code."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)

    code = main(
        [
            str(dataset_path),
            "--json",
        ]
    )
    out = capsys.readouterr().out
    payload = json.loads(out)

    assert code == 0
    assert "counts" in payload
    assert "messages" in payload


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_main_text_success_does_not_count_ok_as_info(
    tmp_path: Path, capsys, dataset_name: str
) -> None:
    """Successful text output should show OK without adding an info count."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)

    code = main([str(dataset_path)])
    out = capsys.readouterr().out

    assert code == 0
    assert f"[OK] {dataset_path}: No issue detected" in out
    assert "Summary: 0 error(s), 0 warning(s), 0 info message(s)" in out


@pytest.mark.parametrize("dataset_name", _REFERENCE_DATASETS)
def test_main_strict_fails_on_warning(tmp_path: Path, dataset_name: str) -> None:
    """In strict mode, warnings should make the command fail."""
    dataset_path = _copy_reference_dataset(tmp_path, dataset_name)
    infos_path = dataset_path / "infos.yaml"
    infos = Infos.from_path(infos_path)
    infos.num_samples["train"] = 11
    infos.save_to_file(infos_path)

    code = main([str(dataset_path), "--strict"])

    assert code in {1, 2}


class _FakeSample:
    """Minimal sample-like object exposing `get_tree` for helper tests."""

    def get_tree(self, time: float | None = None) -> dict[str, str]:  # noqa: ARG002
        """Return a sentinel tree object used by monkeypatched CGU access."""
        return {"tree": "sentinel"}


def test_is_branch_without_data_true_for_none_with_children(monkeypatch) -> None:
    """Branch nodes with children and no data should be ignored by numeric checks."""

    def _fake_get_node_by_path(tree: Any, path: str) -> list[Any]:
        assert tree == {"tree": "sentinel"}
        assert path == "Global/Branch"
        return [
            "Branch",
            None,
            [["Child", 1.0, [], "DataArray_t"]],
            "UserDefinedData_t",
        ]

    monkeypatch.setattr(plaidcheck.CGU, "getNodeByPath", _fake_get_node_by_path)

    assert _is_branch_without_data(_FakeSample(), "Global/Branch")


def test_is_branch_without_data_false_for_none_leaf(monkeypatch) -> None:
    """Leaf nodes with None data must still be reported as invalid values."""

    def _fake_get_node_by_path(tree: Any, path: str) -> list[Any]:
        assert tree == {"tree": "sentinel"}
        assert path == "Global/Leaf"
        return ["Leaf", None, [], "DataArray_t"]

    monkeypatch.setattr(plaidcheck.CGU, "getNodeByPath", _fake_get_node_by_path)

    assert not _is_branch_without_data(_FakeSample(), "Global/Leaf")
    assert _check_numeric_content(None) == "value is None"


def _make_minimal_layout(root: Path) -> Path:
    """Create the minimal expected dataset layout for checker entry checks.

    Args:
        root: Temporary path where the dataset directory is created.

    Returns:
        Path to the dataset root.
    """
    dataset = root / "dataset_min"
    dataset.mkdir()
    (dataset / "infos.yaml").write_text("storage_backend: zarr\n", encoding="utf-8")
    (dataset / "variable_schema.yaml").write_text("{}\n", encoding="utf-8")
    (dataset / "cgns_types.yaml").write_text("{}\n", encoding="utf-8")
    (dataset / "constants").mkdir()
    (dataset / "data").mkdir()
    return dataset


class _FakeSampleForCheck:
    """Sample-like object implementing methods used by `check_dataset`."""

    def __init__(
        self,
        global_value: Any = 1.0,
        field_value: Any = 1.0,
        global_names: list[str] | None = None,
        tree: Any = None,
        checksum: str = "same",
        features: dict[str, Any] | None = None,
    ) -> None:
        self._global_value = global_value
        self._field_value = field_value
        self._global_names = ["G"] if global_names is None else global_names
        self._tree = tree
        self._checksum = checksum
        self._features = {} if features is None else features

    def get_zone_names(self, base: str, time: float) -> list[str]:  # noqa: ARG002
        """Return deterministic zone names for checker traversal.

        Args:
            base: Ignored.
            time: Ignored.

        Returns:
            A single zone name list.
        """
        return ["ZoneA"]

    def get_zone(self, zone: str, base: str, time: float) -> list:  # noqa: ARG002
        """Return an unstructured zone node."""
        return [zone, np.array([[3, 1, 0]]), [], "Zone_t"]

    def get_global_names(self, time: float | None = None) -> list[str]:  # noqa: ARG002
        """Return configured global names."""
        return self._global_names

    def get_feature_by_path(self, path: str, time: float | None = None) -> Any:  # noqa: ARG002
        """Return configured global value.

        Args:
            path: Ignored.

        Returns:
            Global value payload.
        """
        if path in self._features:
            return self._features[path]
        return self._global_value

    def get_tree(self, time: float | None = None):  # noqa: ARG002
        """Return no CGNS tree to disable branch skipping."""
        return self._tree

    def get_all_time_values(self) -> list[float]:
        """Return one time value."""
        return [0.0]

    def get_base_names(self, time: float) -> list[str]:  # noqa: ARG002
        """Return one base name.

        Args:
            time: Ignored.

        Returns:
            A single base name list.
        """
        return ["BaseA"]

    def get_field_names(
        self,
        location: str,  # noqa: ARG002
        zone: str,  # noqa: ARG002
        base: str,  # noqa: ARG002
        time: float,  # noqa: ARG002
    ) -> list[str]:
        """Return one field name.

        Args:
            location: Ignored.
            zone: Ignored.
            base: Ignored.
            time: Ignored.

        Returns:
            A single field name list.
        """
        return ["F"]

    def get_field(self, *args, **kwargs) -> Any:  # noqa: ARG002
        """Return configured field value.

        Returns:
            Field value payload.
        """
        return self._field_value


class _FakeDataset:
    """Dataset-like object of samples without stored array."""

    def __init__(self, n: int) -> None:
        self._n = n

    def __len__(self) -> int:
        """Return dataset size."""
        return self._n

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return no array."""
        return {}


class _FakeConverter:
    """Converter-like object exposing `to_plaid`."""

    def __init__(
        self, samples: list[Any], fail_indices: set[int] | None = None
    ) -> None:
        self._samples = samples
        self._fail_indices = set() if fail_indices is None else fail_indices
        self.feature_requests: list[list[str] | None] = []

    def to_plaid(
        self,
        dataset: _FakeDataset,  # noqa: ARG002
        idx: int,
        features: list[str] | None = None,
    ) -> Any:
        """Return fake sample or raise conversion error.

        Args:
            dataset: Ignored.
            idx: Sample index.

        Returns:
            Fake sample instance.
        """
        self.feature_requests.append(features)
        if idx in self._fail_indices:
            raise RuntimeError("boom")
        return self._samples[idx]


class _FakeSampleWithFeatureFailure:
    """Sample-like object that fails for selected feature paths."""

    def __init__(self, values: dict[str, Any], failing_features: set[str]) -> None:
        self._values = values
        self._failing_features = failing_features

    def get_feature_by_path(self, path: str, time: float | None = None) -> Any:  # noqa: ARG002
        """Return configured values or raise for configured paths.

        Args:
            path: Feature path to read.

        Returns:
            Configured feature value.

        Raises:
            RuntimeError: If the path is configured as failing.
        """
        if path in self._failing_features:
            raise RuntimeError(f"cannot read {path}")
        return self._values[path]

    def get_all_time_values(self) -> list[float]:
        """Return one time value."""
        return [0.0]


class _StrictFakeSampleForCheck(_FakeSampleForCheck):
    """Fake checker sample that raises for unknown problem-definition features."""

    def get_feature_by_path(self, path: str, time: float | None = None) -> Any:  # noqa: ARG002
        """Return only configured features, plus normal checker globals."""
        if path in self._features:
            return self._features[path]
        if path == "Global/G":
            return self._global_value
        raise KeyError(path)


def test_check_numeric_content_all_remaining_branches() -> None:
    """Numeric checker should report all remaining invalid content cases."""
    assert _check_numeric_content([]) == "value is empty"
    assert _check_numeric_content(np.array([1.0, np.nan])) == "contains NaN"
    assert _check_numeric_content(np.array([1.0, np.inf])) == "contains Inf"
    assert (
        _check_numeric_content(np.array([None, "x"], dtype=object))
        == "contains None in object array"
    )


def test_check_problem_definition_sample_reports_conversion_error() -> None:
    """Problem-definition sample conversion failures should be reported."""
    report = CheckReport(messages=[])
    converter = _FakeConverter([_FakeSampleForCheck()], fail_indices={0})

    _check_problem_definition_sample_features(
        pb_name="pb",
        split_dict_name="train_split",
        split_name="train",
        idx=0,
        dataset=_FakeDataset(1),
        converter=converter,
        features=["Input"],
        report=report,
    )

    assert len(report.messages) == 1
    msg = report.messages[0]
    assert msg.severity == "error"
    assert msg.code == "PB_DEF_SAMPLE_CONVERSION_ERROR"
    assert msg.location == "problem_definitions/pb/train_split/train[0]"
    assert msg.message == "boom"


def test_check_problem_definition_sample_reports_feature_read_error_and_continues() -> (
    None
):
    """Feature read failures should be reported without stopping later checks."""
    report = CheckReport(messages=[])
    sample = _FakeSampleWithFeatureFailure(
        values={"Good": np.array([1.0]), "BadValue": np.array([np.nan])},
        failing_features={"Unreadable"},
    )
    converter = _FakeConverter([sample])

    _check_problem_definition_sample_features(
        pb_name="pb",
        split_dict_name="test_split",
        split_name="test",
        idx=0,
        dataset=_FakeDataset(1),
        converter=converter,
        features=["Unreadable", "Good", "BadValue"],
        report=report,
    )

    assert any(
        msg.severity == "error"
        and msg.code == "PB_DEF_FEATURE_READ_ERROR"
        and msg.location == "problem_definitions/pb/test_split/test[0] Unreadable"
        and msg.message == "cannot read Unreadable"
        for msg in report.messages
    )
    # Numeric content is intentionally not re-checked here: it is already
    # validated by the per-split loop in `check_dataset`.
    assert not any(
        msg.code == "PB_DEF_INVALID_FEATURE_VALUE" for msg in report.messages
    )


def test_check_problem_definition_first_sample_feature_keys_reports_errors() -> None:
    """First-sample feature-key helper should report conversion/read/None errors."""
    report_conversion = CheckReport(messages=[])
    _check_problem_definition_first_sample_feature_keys(
        pb_name="pb",
        split_dict_name="train_split",
        split_name="train",
        idx=0,
        dataset=_FakeDataset(1),
        converter=_FakeConverter([_StrictFakeSampleForCheck()], fail_indices={0}),
        input_features=["Input"],
        output_features=["Output"],
        report=report_conversion,
    )
    assert report_conversion.messages[0].code == (
        "PB_DEF_FEATURE_KEY_SAMPLE_CONVERSION_ERROR"
    )

    report_features = CheckReport(messages=[])
    _check_problem_definition_first_sample_feature_keys(
        pb_name="pb",
        split_dict_name="train_split",
        split_name="train",
        idx=0,
        dataset=_FakeDataset(1),
        converter=_FakeConverter([_StrictFakeSampleForCheck(features={"Input": None})]),
        input_features=["Input", "MissingInput"],
        output_features=["MissingOutput"],
        report=report_features,
    )
    assert any(
        msg.code == "PB_DEF_INPUT_FEATURE_NOT_IN_SAMPLE"
        and msg.message == "feature value is None"
        for msg in report_features.messages
    )
    assert any(
        msg.code == "PB_DEF_OUTPUT_FEATURE_NOT_IN_SAMPLE"
        for msg in report_features.messages
    )

    report_optional = CheckReport(messages=[])
    _check_problem_definition_first_sample_feature_keys(
        pb_name="pb",
        split_dict_name="test_split",
        split_name="test",
        idx=0,
        dataset=_FakeDataset(1),
        converter=_FakeConverter(
            [
                _FakeSampleForCheck(
                    features={"Input": np.array([1.0]), "MissingOutput": None}
                )
            ]
        ),
        input_features=["Input"],
        output_features=["MissingOutput"],
        report=report_optional,
        optional_features={"MissingOutput"},
    )
    assert report_optional.messages == []


def test_check_problem_definition_sample_accepts_absent_optional_features() -> None:
    """Absent optional features are skipped while present ones are still read."""
    report = CheckReport(messages=[])
    sample = _FakeSampleWithFeatureFailure(
        values={"Input": np.array([1.0]), "MissingOutput": None},
        failing_features={"BrokenOutput"},
    )
    converter = _FakeConverter([sample])

    _check_problem_definition_sample_features(
        pb_name="pb",
        split_dict_name="test_split",
        split_name="test",
        idx=0,
        dataset=_FakeDataset(1),
        converter=converter,
        features=["Input", "MissingOutput", "BrokenOutput"],
        report=report,
        optional_features={"MissingOutput", "BrokenOutput"},
    )

    assert [
        (msg.code, msg.location)
        for msg in report.messages
        if msg.code == "PB_DEF_FEATURE_READ_ERROR"
    ] == [
        (
            "PB_DEF_FEATURE_READ_ERROR",
            "problem_definitions/pb/test_split/test[0] BrokenOutput",
        )
    ]


def test_is_branch_without_data_false_variants(monkeypatch) -> None:
    """Branch helper should return False for missing tree/node/children layout."""

    class _SampleNoTree:
        def get_tree(self, time: float | None = None):  # noqa: ARG002
            return None

    class _SampleWithTree:
        def get_tree(self, time: float | None = None):  # noqa: ARG002
            return {"tree": 1}

    assert not _is_branch_without_data(_SampleNoTree(), "any")

    monkeypatch.setattr(plaidcheck.CGU, "getNodeByPath", lambda _tree, _path: None)
    assert not _is_branch_without_data(_SampleWithTree(), "any")

    monkeypatch.setattr(
        plaidcheck.CGU, "getNodeByPath", lambda _tree, _path: ["X", None]
    )
    assert not _is_branch_without_data(_SampleWithTree(), "any")


def test_check_dataset_loader_failures_and_header_validations(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Checker should report infos/metadata/init failures and header errors."""
    dataset = _make_minimal_layout(tmp_path)

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: (_ for _ in ()).throw(RuntimeError("infos")),  # noqa: ARG005
    )
    report_infos = check_dataset(dataset)
    assert any(msg.code == "INFOS_READ_ERROR" for msg in report_infos.messages)

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 1}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: (_ for _ in ()).throw(RuntimeError("meta")),  # noqa: ARG005
    )
    report_meta = check_dataset(dataset)
    assert any(msg.code == "METADATA_READ_ERROR" for msg in report_meta.messages)

    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {}, {"train": {}}, None),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: (_ for _ in ()).throw(RuntimeError("init")),  # noqa: ARG005
    )
    report_init = check_dataset(dataset)
    assert any(msg.code == "DATASET_INIT_ERROR" for msg in report_init.messages)

    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: ({"train": _FakeDataset(0)}, {"train": _FakeConverter([])}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: Infos.model_construct(  # noqa: ARG005
            owner="owner",
            license="license",
            storage_backend=12,
            num_samples="bad",
        ),
    )
    report_header = check_dataset(dataset)
    assert any(msg.code == "BACKEND_MISSING" for msg in report_header.messages)
    assert any(msg.code == "NUM_SAMPLES_INVALID" for msg in report_header.messages)


def test_check_dataset_split_and_data_warnings_and_duplicates(
    tmp_path: Path, monkeypatch
) -> None:
    """Checker should report split errors, warnings and duplicated samples."""
    dataset = _make_minimal_layout(tmp_path)

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 3}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck, "load_metadata_from_disk", lambda _path: ({}, {"Var": {}}, {}, None)
    )

    monkeypatch.setattr(
        plaidcheck.CGU,
        "getNodeByPath",
        lambda tree, path: [  # noqa: ARG005
            "Branch",
            None,
            [["child", 1.0, [], "DataArray_t"]],
            "UserDefinedData_t",
        ],
    )

    samples = [
        _FakeSampleForCheck(global_value=1.0, field_value=1.0, checksum="dup"),
        _FakeSampleForCheck(
            global_value=np.array([np.nan]),
            field_value=np.array([np.nan]),
            tree={"branch": 1},
            checksum="unique",
        ),
        _FakeSampleForCheck(
            global_value=np.array([np.nan]),
            field_value=np.array([np.nan]),
            checksum="dup",
        ),
    ]
    converter = _FakeConverter(samples=samples)
    datasetdict = {"train": _FakeDataset(3)}
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: (datasetdict, {"train": converter}),  # noqa: ARG005
    )
    monkeypatch.setattr(plaidcheck, "compute_checksum", lambda sample: sample._checksum)

    report = check_dataset(dataset, splits=["train", "ghost"])

    assert any(msg.code == "UNKNOWN_SPLIT" for msg in report.messages)
    assert any(msg.code == "MISSING_CONSTANT_SCHEMA" for msg in report.messages)
    assert any(msg.code == "MISSING_CONSTANT_VALUES" for msg in report.messages)
    assert any(msg.code == "INVALID_DATA_VALUE A" for msg in report.messages)
    assert [m.location for m in report.messages if m.code == "DUPLICATED_DATA"] == [
        "train[0], train[2]"
    ]


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_main_missing_split(tmp_path: Path, capsys, backend: str) -> None:
    """A declared non-empty split absent from disk should fail the check."""
    source = _copy_reference_dataset(tmp_path)
    datasets, converters = init_from_disk(source)
    dataset = tmp_path / backend
    save_to_disk(
        dataset,
        lambda idx: converters["train"].to_plaid(datasets["train"], idx),
        ids={"train": [0], "test": [1]},
        infos=Infos(owner="owner", license="license"),
        backend=backend,
    )
    assert main([str(dataset)]) == 0
    shutil.rmtree(dataset / "data" / "test")
    capsys.readouterr()

    assert main([str(dataset), "--json"]) == 1
    messages = json.loads(capsys.readouterr().out)["messages"]
    assert [(m["code"], m["location"]) for m in messages] == [("MISSING_SPLIT", "test")]

    # Only the selected splits are checked.
    assert main([str(dataset), "--split", "train"]) == 0
    assert main([str(dataset), "--split", "test"]) == 1

    # A split declared with 0 samples needs no directory.
    infos_path = dataset / "infos.yaml"
    infos_path.write_text(infos_path.read_text().replace("test: 1", "test: 0"))
    assert main([str(dataset)]) == 0
    assert main([str(dataset), "--split", "test"]) == 0


def test_check_dataset_without_num_samples_has_no_missing_split(tmp_path: Path) -> None:
    """Infos without num_samples should only report the undeclared disk splits."""
    dataset = _copy_reference_dataset(tmp_path)
    infos_path = dataset / "infos.yaml"
    infos_path.write_text(
        infos_path.read_text().replace("num_samples:\n  test: 10\n  train: 10\n", "")
    )

    report = check_dataset(dataset, show_progress=False)

    assert {m.code for m in report.messages} == {"NUM_SAMPLES_MISSING_SPLIT"}


def test_check_dataset_names_duplicated_samples(tmp_path: Path) -> None:
    """Duplicate warnings should name every identical sample, across splits."""
    dataset = _copy_reference_dataset(tmp_path)
    for copied in ("train/sample_000000005", "test/sample_000000002"):
        shutil.rmtree(dataset / "data" / copied)
        shutil.copytree(
            dataset / "data" / "train" / "sample_000000003", dataset / "data" / copied
        )

    report = check_dataset(dataset, show_progress=False)

    assert [m.location for m in report.messages if m.code == "DUPLICATED_DATA"] == [
        "test[2], train[3], train[5]"
    ]


def test_check_dataset_reports_global_shape_mismatch(
    tmp_path: Path, monkeypatch
) -> None:
    """Globals with inconsistent shapes across samples should be reported."""
    dataset = _make_minimal_layout(tmp_path)

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 2}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {"Var": {}}, {"train": {}}, None),  # noqa: ARG005
    )
    samples = [
        _FakeSampleForCheck(global_value=np.array(1.0)),
        _FakeSampleForCheck(global_value=np.array([1.0, 2.0])),
    ]
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: (  # noqa: ARG005
            {"train": _FakeDataset(2)},
            {"train": _FakeConverter(samples)},
        ),
    )

    report = check_dataset(dataset, splits=["train"])

    mismatch_msgs = [m for m in report.messages if m.code == "GLOBAL_SHAPE_MISMATCH"]
    assert len(mismatch_msgs) == 1
    assert mismatch_msgs[0].severity == "error"
    assert "G" in mismatch_msgs[0].location


def test_check_dataset_sample_conversion_error(tmp_path: Path, monkeypatch) -> None:
    """Checker should emit conversion errors when converter fails on an index."""
    dataset = _make_minimal_layout(tmp_path)

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 1}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {"Var": {}}, {"train": {}}, None),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: (  # noqa: ARG005
            {"train": _FakeDataset(1)},
            {"train": _FakeConverter([_FakeSampleForCheck()], fail_indices={0})},
        ),
    )

    report = check_dataset(dataset, splits=["train"])

    assert any(msg.code == "SAMPLE_CONVERSION_ERROR" for msg in report.messages)


def test_check_dataset_init_keyerror_reported_as_missing_split(
    tmp_path: Path, monkeypatch
) -> None:
    """KeyError raised by `init_from_disk` should map to NUM_SAMPLES_MISSING_SPLIT."""
    dataset = _make_minimal_layout(tmp_path)

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 1}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {"Var": {}}, {"train": {}}, None),  # noqa: ARG005
    )

    def _raise_key_error(path):  # noqa: ARG001
        raise KeyError("ghost_split")

    monkeypatch.setattr(plaidcheck, "init_from_disk", _raise_key_error)

    report = check_dataset(dataset)

    assert any(msg.code == "NUM_SAMPLES_MISSING_SPLIT" for msg in report.messages)
    assert any("ghost_split" in msg.message for msg in report.messages)
    assert not any(msg.code == "DATASET_INIT_ERROR" for msg in report.messages)


def test_check_dataset_missing_num_samples_split_is_clear(
    tmp_path: Path, monkeypatch
) -> None:
    """Missing split declarations should not be reported as opaque KeyErrors."""
    dataset = _make_minimal_layout(tmp_path)
    (dataset / "data" / "OOD").mkdir()

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 1}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {"Var": {}}, {"train": {}}, None),  # noqa: ARG005
    )

    report = check_dataset(dataset)

    assert any(msg.code == "NUM_SAMPLES_MISSING_SPLIT" for msg in report.messages)
    assert not any(msg.code == "DATASET_INIT_ERROR" for msg in report.messages)
    assert any("OOD" in msg.message for msg in report.messages)


def test_check_dataset_problem_definition_validation_paths(
    tmp_path: Path, monkeypatch
) -> None:
    """Checker should cover problem-definition read/validation branches."""
    dataset = _make_minimal_layout(tmp_path)
    (dataset / "problem_definitions").mkdir()

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 2}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: (  # noqa: ARG005
            {"train": {"Known": 1.0}},
            {"KnownVar": {}},
            {"train": {}},
            None,
        ),
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: (  # noqa: ARG005
            {"train": _FakeDataset(2)},
            {"train": _FakeConverter([_FakeSampleForCheck(), _FakeSampleForCheck()])},
        ),
    )

    monkeypatch.setattr(
        plaidcheck,
        "load_problem_definitions_from_disk",
        lambda path: (_ for _ in ()).throw(RuntimeError("pb")),  # noqa: ARG005
    )
    report_read = check_dataset(dataset)
    assert any(msg.code == "PB_DEF_READ_ERROR" for msg in report_read.messages)

    class _PBDef:
        def __init__(self, train_split, test_split):
            self.input_features = ["UnknownInput"]
            self.output_features = ["UnknownOutput"]
            self.train_split = train_split
            self.test_split = test_split

    pb_defs = {
        "pb_many": _PBDef(train_split={"train": [0], "other": [1]}, test_split=None),
        "pb_unknown_split": _PBDef(train_split={"ghost": [0]}, test_split=None),
        "pb_indices": _PBDef(
            train_split={"train": [0, 0, -1, 9]}, test_split={"train": "all"}
        ),
    }
    monkeypatch.setattr(
        plaidcheck,
        "load_problem_definitions_from_disk",
        lambda path: pb_defs,  # noqa: ARG005
    )
    report_pb = check_dataset(dataset)

    assert any(msg.code == "PB_DEF_UNKNOWN_INPUT" for msg in report_pb.messages)
    assert any(msg.code == "PB_DEF_UNKNOWN_OUTPUT" for msg in report_pb.messages)
    assert any(msg.code == "PB_DEF_UNKNOWN_SPLIT" for msg in report_pb.messages)
    assert any(msg.code == "PB_DEF_DUPLICATE_INDICES" for msg in report_pb.messages)
    assert any(msg.code == "PB_DEF_OUT_OF_RANGE_INDICES" for msg in report_pb.messages)


def test_check_dataset_problem_definition_instantiates_filtered_features(
    tmp_path: Path, monkeypatch
) -> None:
    """Problem definitions should instantiate exact train/test feature subsets."""
    dataset = _make_minimal_layout(tmp_path)
    (dataset / "problem_definitions").mkdir()

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 1, "train_extra": 1, "test": 1}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: (  # noqa: ARG005
            {"train": {}, "train_extra": {}, "test": {}},
            {"Input": {}, "Output": {}},
            {"train": {}, "train_extra": {}, "test": {}},
            None,
        ),
    )

    train_converter = _FakeConverter(
        [
            _FakeSampleForCheck(
                features={"Input": np.array([1.0]), "Output": np.array([np.nan])}
            )
        ]
    )
    test_converter = _FakeConverter(
        [
            _FakeSampleForCheck(
                features={"Input": np.array([2.0]), "Output": np.array([np.nan])}
            )
        ]
    )
    train_extra_converter = _FakeConverter(
        [
            _FakeSampleForCheck(
                features={"Input": np.array([3.0]), "Output": np.array([np.nan])}
            )
        ]
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: (  # noqa: ARG005
            {
                "train": _FakeDataset(1),
                "train_extra": _FakeDataset(1),
                "test": _FakeDataset(1),
            },
            {
                "train": train_converter,
                "train_extra": train_extra_converter,
                "test": test_converter,
            },
        ),
    )

    class _PBDef:
        input_features = ["Input"]
        output_features = ["Output"]
        train_split = {"train": [0], "train_extra": [0]}
        test_split = {"test": [0]}

    monkeypatch.setattr(
        plaidcheck,
        "load_problem_definitions_from_disk",
        lambda path: {"pb": _PBDef()},  # noqa: ARG005
    )

    report = check_dataset(dataset, show_progress=False)

    assert [request for request in train_converter.feature_requests if request] == [
        ["Input", "Output"]
    ]
    assert [
        request for request in train_extra_converter.feature_requests if request
    ] == [["Input", "Output"]]
    assert [request for request in test_converter.feature_requests if request] == [
        ["Input", "Output"]
    ]
    # The pb-def loop no longer re-checks numeric content; it only verifies that
    # the requested feature subset can be converted and read back.
    assert not any(
        msg.code == "PB_DEF_INVALID_FEATURE_VALUE" for msg in report.messages
    )


def test_check_dataset_problem_definition_checks_first_sample_feature_keys(
    tmp_path: Path, monkeypatch
) -> None:
    """Problem features must resolve to non-None values on first split sample."""
    dataset = _make_minimal_layout(tmp_path)
    (dataset / "problem_definitions").mkdir()

    monkeypatch.setattr(
        plaidcheck, "load_infos_from_disk", lambda _: _infos({"train": 2})
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: (  # noqa: ARG005
            {"train": {}},
            {"Input": {}, "NoneOutput": {}, "MissingInput": {}, "MissingOutput": {}},
            {"train": {}},
            None,
        ),
    )
    converter = _FakeConverter(
        [
            _StrictFakeSampleForCheck(
                features={"Input": np.array([1.0]), "NoneOutput": None}
            ),
            _StrictFakeSampleForCheck(
                features={
                    "Input": np.array([1.0]),
                    "MissingInput": np.array([1.0]),
                    "NoneOutput": np.array([1.0]),
                    "MissingOutput": np.array([1.0]),
                }
            ),
        ]
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: ({"train": _FakeDataset(2)}, {"train": converter}),  # noqa: ARG005
    )

    class _PBDef:
        input_features = ["Input", "MissingInput"]
        output_features = ["NoneOutput", "MissingOutput"]
        train_split = {"train": "all"}
        test_split = None

    monkeypatch.setattr(
        plaidcheck,
        "load_problem_definitions_from_disk",
        lambda path: {"pb": _PBDef()},  # noqa: ARG005
    )

    report = check_dataset(dataset, show_progress=False)

    assert any(
        msg.code == "PB_DEF_INPUT_FEATURE_NOT_IN_SAMPLE" for msg in report.messages
    )
    assert any(
        msg.code == "PB_DEF_OUTPUT_FEATURE_NOT_IN_SAMPLE" for msg in report.messages
    )
    assert any("feature value is None" in msg.message for msg in report.messages)


class _FakeProblemDefinition:
    """Minimal problem definition driven by test cases."""

    def __init__(self, train_split, test_split) -> None:
        self.input_features = ["Input"]
        self.output_features = ["Output"]
        self.train_split = train_split
        self.test_split = test_split


def _fake_problem_check(
    monkeypatch,
    tmp_path: Path,
    *,
    splits: dict[str, Any],
    splits_features: dict[str, dict[str, Any]],
    pb_defs: dict[str, Any],
) -> CheckReport:
    """Run the checker on fake splits and problem definitions."""
    dataset = _make_minimal_layout(tmp_path)
    (dataset / "problem_definitions").mkdir()
    monkeypatch.setattr(
        plaidcheck, "load_infos_from_disk", lambda _: _infos(dict.fromkeys(splits, 1))
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda _: (
            {split: {} for split in splits},
            {"Input": {}, "Output": {}},
            {split: {} for split in splits},
            None,
        ),
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda _: (
            {split: _FakeDataset(1) for split in splits},
            {
                split: _FakeConverter(
                    [_FakeSampleForCheck(features=features, checksum=split)]
                )
                for split, features in splits_features.items()
            },
        ),
    )
    monkeypatch.setattr(plaidcheck, "compute_checksum", lambda sample: sample._checksum)
    monkeypatch.setattr(
        plaidcheck, "load_problem_definitions_from_disk", lambda _: pb_defs
    )
    return check_dataset(dataset, show_progress=False)


def test_check_dataset_split_roles_follow_declarations(tmp_path, monkeypatch) -> None:
    """Declared train/test roles, not split names, decide if outputs are required."""
    report = _fake_problem_check(
        monkeypatch,
        tmp_path,
        splits={"train": None, "test": None},
        splits_features={
            "train": {"Input": np.array([2.0]), "Output": None},
            "test": {"Input": np.array([1.0]), "Output": None},
        },
        pb_defs={
            "pb": _FakeProblemDefinition(
                train_split={"test": "all"}, test_split={"train": "all"}
            )
        },
    )

    output_errors = [msg for msg in report.messages if "Output" in msg.location]
    assert {msg.location for msg in output_errors} == {
        "problem_definitions/pb/train_split/test[0] Output"
    }
    assert {msg.code for msg in output_errors} == {
        "PB_DEF_OUTPUT_FEATURE_NOT_IN_SAMPLE",
        "PB_DEF_FEATURE_READ_ERROR",
    }


def test_check_dataset_requires_inputs_on_test_split(tmp_path, monkeypatch) -> None:
    """Inputs stay mandatory for samples declared in test_split."""
    report = _fake_problem_check(
        monkeypatch,
        tmp_path,
        splits={"holdout": None},
        splits_features={
            "holdout": {"Input": None, "Output": None},
        },
        pb_defs={
            "pb": _FakeProblemDefinition(train_split={}, test_split={"holdout": "all"})
        },
    )

    input_errors = [msg for msg in report.messages if "Input" in msg.location]
    assert {msg.location for msg in input_errors} == {
        "problem_definitions/pb/test_split/holdout[0] Input"
    }
    assert {msg.code for msg in input_errors} == {
        "PB_DEF_INPUT_FEATURE_NOT_IN_SAMPLE",
        "PB_DEF_FEATURE_READ_ERROR",
    }
    assert not any("Output" in msg.location for msg in report.messages)


def test_check_dataset_test_outputs_validated_when_present(
    tmp_path, monkeypatch
) -> None:
    """Present test outputs still report read errors."""

    class _ReadFailSample(_FakeSampleForCheck):
        def get_feature_by_path(
            self,
            path: str,
            time: float | None = None,  # noqa: ARG002
        ) -> Any:
            if path == "Output":
                raise RuntimeError("cannot read Output")
            if path in self._features:
                return self._features[path]
            return self._global_value

    dataset = _make_minimal_layout(tmp_path)
    (dataset / "problem_definitions").mkdir()
    sample = _ReadFailSample(
        features={"Input": np.array([1.0]), "Output": np.array([2.0])}
    )
    monkeypatch.setattr(
        plaidcheck, "load_infos_from_disk", lambda _: _infos({"holdout": 1})
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda _: ({"holdout": {}}, {"Input": {}, "Output": {}}, {"holdout": {}}, None),
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda _: ({"holdout": _FakeDataset(1)}, {"holdout": _FakeConverter([sample])}),
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_problem_definitions_from_disk",
        lambda _: {
            "pb": _FakeProblemDefinition(train_split={}, test_split={"holdout": "all"})
        },
    )
    monkeypatch.setattr(plaidcheck, "compute_checksum", lambda _: "checksum")

    report = check_dataset(dataset, show_progress=False)

    output_errors = [msg for msg in report.messages if msg.code.startswith("PB_DEF_")]
    assert {msg.code for msg in output_errors} == {
        "PB_DEF_OUTPUT_FEATURE_NOT_IN_SAMPLE",
        "PB_DEF_FEATURE_READ_ERROR",
    }
    assert all(" Output" in msg.location for msg in output_errors)


def test_check_dataset_sample_shared_by_problem_definitions(
    tmp_path, monkeypatch
) -> None:
    """A sample tested by one definition is still trained by another."""
    report = _fake_problem_check(
        monkeypatch,
        tmp_path,
        splits={"shared": None},
        splits_features={"shared": {"Input": np.array([1.0]), "Output": None}},
        pb_defs={
            "pb_test": _FakeProblemDefinition(
                train_split={}, test_split={"shared": "all"}
            ),
            "pb_train": _FakeProblemDefinition(
                train_split={"shared": "all"}, test_split={}
            ),
        },
    )

    assert not any(
        "problem_definitions/pb_test" in msg.location for msg in report.messages
    )
    errors = [
        msg for msg in report.messages if "problem_definitions/pb_train" in msg.location
    ]
    assert {msg.location for msg in errors} == {
        "problem_definitions/pb_train/train_split/shared[0] Output"
    }
    assert {msg.code for msg in errors} == {
        "PB_DEF_OUTPUT_FEATURE_NOT_IN_SAMPLE",
        "PB_DEF_FEATURE_READ_ERROR",
    }


def test_check_dataset_filters_problem_definitions(tmp_path: Path, monkeypatch) -> None:
    """Selected problem definitions should be checked without checking others."""
    dataset = _make_minimal_layout(tmp_path)
    (dataset / "problem_definitions").mkdir()

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 1}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {"Input": {}, "Output": {}}, {"train": {}}, None),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: (  # noqa: ARG005
            {"train": _FakeDataset(1)},
            {"train": _FakeConverter([_FakeSampleForCheck()])},
        ),
    )

    class _PBDef:
        def __init__(self, input_features, output_features, train_split):
            self.input_features = input_features
            self.output_features = output_features
            self.train_split = train_split
            self.test_split = None

    monkeypatch.setattr(
        plaidcheck,
        "load_problem_definitions_from_disk",
        lambda path: {  # noqa: ARG005
            "selected": _PBDef(["Input"], ["Output"], {"train": [0]}),
            "skipped": _PBDef(["UnknownInput"], ["UnknownOutput"], {"ghost": [0]}),
        },
    )

    report = check_dataset(
        dataset,
        show_progress=False,
        problem_definitions=["selected"],
    )

    assert not any(
        "problem_definitions/skipped" in msg.location for msg in report.messages
    )
    assert not any(msg.code == "PB_DEF_UNKNOWN_INPUT" for msg in report.messages)
    assert not any(msg.code == "PB_DEF_UNKNOWN_SPLIT" for msg in report.messages)


def test_check_dataset_reports_unknown_requested_problem_definition(
    tmp_path: Path, monkeypatch
) -> None:
    """Unknown requested problem definitions should be reported explicitly."""
    dataset = _make_minimal_layout(tmp_path)
    (dataset / "problem_definitions").mkdir()

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 0}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {"Input": {}}, {"train": {}}, None),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: ({"train": _FakeDataset(0)}, {"train": _FakeConverter([])}),  # noqa: ARG005
    )

    class _PBDef:
        input_features = ["Input"]
        output_features = []
        train_split = {"train": []}
        test_split = None

    monkeypatch.setattr(
        plaidcheck,
        "load_problem_definitions_from_disk",
        lambda path: {"known": _PBDef()},  # noqa: ARG005
    )

    report = check_dataset(
        dataset,
        show_progress=False,
        problem_definitions=["ghost"],
    )

    assert any(msg.code == "PB_DEF_UNKNOWN" for msg in report.messages)
    assert any("known" in msg.message for msg in report.messages)


def test_check_dataset_problem_definition_read_error_names_yaml_file(
    tmp_path: Path, monkeypatch
) -> None:
    """Problem-definition read errors should identify the offending YAML file."""
    dataset = _make_minimal_layout(tmp_path)
    pb_def_dir = dataset / "problem_definitions"
    pb_def_dir.mkdir()
    (pb_def_dir / "bad_definition.yaml").write_text(
        "input_features: [in]\noutput_features: [out]\nunexpected_key: value\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        plaidcheck,
        "load_infos_from_disk",
        lambda path: _infos({"train": 0}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "load_metadata_from_disk",
        lambda path: ({"train": {}}, {"Known": {}}, {"train": {}}, None),  # noqa: ARG005
    )
    monkeypatch.setattr(
        plaidcheck,
        "init_from_disk",
        lambda path: ({"train": _FakeDataset(0)}, {"train": _FakeConverter([])}),  # noqa: ARG005
    )

    report = check_dataset(dataset)

    assert any(msg.code == "PB_DEF_READ_ERROR" for msg in report.messages)
    assert any("bad_definition.yaml" in msg.message for msg in report.messages)
    assert any("extra_forbidden" in msg.message for msg in report.messages)


def test_main_strict_returns_warning_exit_code(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    """Main should return exit code 2 when strict mode sees warnings only."""
    report = CheckReport(messages=[])
    report.add("warning", "W", "loc", "msg")

    monkeypatch.setattr(
        plaidcheck,
        "check_dataset",
        lambda path, splits=None, show_progress=True, problem_definitions=None: report,  # noqa: ARG005
    )
    code = main([str(tmp_path), "--strict"])
    _ = capsys.readouterr().out

    assert code == 2


def test_main_json_disables_progress(monkeypatch, tmp_path: Path, capsys) -> None:
    """JSON mode should disable progress bars and forward CLI filters."""
    seen: dict[str, Any] = {}
    report = CheckReport(messages=[])

    def _fake_check_dataset(
        path,  # noqa: ARG001
        splits=None,  # noqa: ARG001
        show_progress=True,
        problem_definitions=None,
    ):
        seen["show_progress"] = show_progress
        seen["problem_definitions"] = problem_definitions
        return report

    monkeypatch.setattr(plaidcheck, "check_dataset", _fake_check_dataset)

    code = main([str(tmp_path), "--json", "--problem-definition", "pb"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["counts"] == {"error": 0, "warning": 0, "info": 0}
    assert seen["show_progress"] is False
    assert seen["problem_definitions"] == ["pb"]


def _write_dataset(path: Path, samples: list[Sample], backend: str) -> Path:
    save_to_disk(
        path, samples.__getitem__, {"train": range(len(samples))}, backend=backend
    )
    return path


def _zone_samples(zone_shape: Any) -> list[Sample]:
    samples = []
    for index in range(2):
        sample = Sample()
        sample.init_base(3, 3, "Base", time=0.0)
        zone = np.array(zone_shape, order="F")
        sample.init_zone(zone, zone="Zone", base="Base", time=0.0)
        sample.add_global("TimeStep", 1.0 + index, time=0.0)
        samples.append(sample)
    return samples


def _codes(path: Path) -> list[str]:
    return [m.code for m in check_dataset(path, show_progress=False).messages]


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
@pytest.mark.parametrize(
    "zone_shape",
    [
        [[6, 2, 0]],
        [[3, 2, 0], [4, 3, 0]],
        [[3, 2, 0], [4, 3, 0], [5, 4, 0]],
        [[1, 0, 0], [1, 0, 0], [1, 0, 0]],
        # Unstructured sizes padded with zeros
        [[6, 2, 0], [0, 0, 0], [0, 0, 0]],
    ],
)
def test_check_dataset_accepts_valid_zones(tmp_path, backend, zone_shape) -> None:
    path = _write_dataset(tmp_path / "dataset", _zone_samples(zone_shape), backend)

    assert _codes(path) == []


@pytest.mark.parametrize("ndim", [2, 3])
def test_check_dataset_reports_transposed_zone(tmp_path, ndim) -> None:
    transposed = np.array([[3, 2, 0], [4, 3, 0], [5, 4, 0]])[:ndim].T
    path = _write_dataset(tmp_path / "dataset", _zone_samples(transposed), "cgns")

    assert _codes(path) == ["TRANSPOSED_ZONE"] * 2


@pytest.mark.parametrize("backend", ["zarr", "hf_datasets"])
def test_check_dataset_reports_dropped_features(tmp_path, backend) -> None:
    """Old versions kept only the type of the names starting with ``Time``."""
    samples = _zone_samples([[6, 2, 0]])
    path = _write_dataset(tmp_path / "dataset", samples, backend)
    assert _codes(path) == []

    types_path = path / "cgns_types.yaml"
    with types_path.open("a", encoding="utf-8") as f:
        f.write("Base/Zone/Time_avg: DataArray_t\n")
    messages = check_dataset(path, show_progress=False).messages

    assert [(m.severity, m.code) for m in messages] == [("warning", "DROPPED_FEATURES")]
    assert "['Base/Zone/Time_avg']" in messages[0].message


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_check_dataset_reports_duplicated_field(tmp_path, backend) -> None:
    samples = _zone_samples([[3, 1, 0]])
    for sample in samples:
        zone = sample.get_zone("Zone", "Base")
        for name in ("SolutionA", "SolutionB"):
            solution = CGL.newFlowSolution(zone, name, gridlocation="Vertex")
            CGL.newDataArray(solution, "f", np.arange(3.0))
    path = _write_dataset(tmp_path / "dataset", samples, backend)

    assert _codes(path) == ["DUPLICATED_FIELD"] * 2


def test_check_dataset_reports_duplicated_time(tmp_path) -> None:
    samples = _zone_samples([[6, 2, 0]])
    path = _write_dataset(tmp_path / "dataset", samples, "cgns")
    meshes = path / "data" / "train" / "sample_000000001" / "meshes"
    shutil.copy(meshes / "mesh_000000000.cgns", meshes / "mesh_000000001.cgns")

    messages = check_dataset(path, show_progress=False).messages

    assert [(m.code, m.location) for m in messages] == [("DUPLICATED_TIME", "train[1]")]


def _messages(path: Path) -> list[tuple[str, str, str]]:
    messages = check_dataset(path, show_progress=False).messages
    return [(m.code, m.location, m.message) for m in messages]


def _transient_samples() -> list[Sample]:
    """Two valid samples with a moving node and the same globals at times 0, 1 and 2."""
    samples = []
    for index in range(2):
        sample = Sample()
        for time in (0.0, 1.0, 2.0):
            sample.init_base(2, 2, "Base", time=time)
            sample.init_zone(np.array([[3, 1, 0]]), zone="Zone", base="Base", time=time)
            nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0 + index + time]])
            sample.set_nodes(nodes, zone="Zone", base="Base", time=time)
            sample.add_global("varying", 1.0 + index + time, time=time)
            sample.add_global("constant", np.array([2.0, 3.0 + index]), time=time)
        samples.append(sample)
    return samples


_BACKENDS = ["cgns", "hf_datasets", "zarr"]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_check_dataset_reports_nan_in_globals_at_each_time(tmp_path, backend) -> None:
    samples = _transient_samples()
    samples[1].add_global("varying", np.nan, time=1.0)
    samples[1].add_global("partial", np.array([0.0, np.nan]), time=1.0)
    samples[1].add_global("partial", np.array([1.0, np.nan]), time=2.0)
    path = _write_dataset(tmp_path / "dataset", samples, backend)

    assert sorted(_messages(path)) == [
        ("INVALID_DATA_VALUE A", "train[1][1.0] global/partial", "contains NaN"),
        ("INVALID_DATA_VALUE A", "train[1][1.0] global/varying", "contains NaN"),
        ("INVALID_DATA_VALUE A", "train[1][2.0] global/partial", "contains NaN"),
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_check_dataset_reports_nan_in_coordinates(tmp_path, backend) -> None:
    samples = _transient_samples()
    nodes = np.array([[0.0, 0.0], [np.nan, 0.0], [0.0, 5.0]])
    samples[1].set_nodes(nodes, zone="Zone", base="Base", time=1.0)
    path = _write_dataset(tmp_path / "dataset", samples, backend)

    location = "train[1][1.0] Base/Zone/GridCoordinates/CoordinateX"
    assert _messages(path) == [("INVALID_DATA_VALUE A", location, "contains NaN")]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_check_dataset_reports_value_kept_over_time_once(tmp_path, backend) -> None:
    samples = _transient_samples()
    for time in (0.0, 1.0, 2.0):
        samples[1].add_global("constant", np.array([2.0, np.nan]), time=time)
        nodes = np.array([[0.0, 0.0], [np.inf, 0.0], [0.0, 5.0 + time]])
        samples[1].set_nodes(nodes, zone="Zone", base="Base", time=time)
    path = _write_dataset(tmp_path / "dataset", samples, backend)

    kept = "(same value at times [0.0, 1.0, 2.0])"
    coordinate = "train[1][0.0] Base/Zone/GridCoordinates/CoordinateX"
    assert sorted(_messages(path)) == [
        ("INVALID_DATA_VALUE A", coordinate, f"contains Inf {kept}"),
        (
            "INVALID_DATA_VALUE A",
            "train[1][0.0] global/constant",
            f"contains NaN {kept}",
        ),
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_check_dataset_accepts_global_absent_at_some_times(tmp_path, backend) -> None:
    samples = _transient_samples()
    for index, sample in enumerate(samples):
        sample.add_global("late", 7.0 + index, time=1.0)
    path = tmp_path / "dataset"
    problem = ProblemDefinition(
        input_features=["Global/late"],
        output_features=["Global/varying"],
        train_split={"train": "all"},
        test_split={},
    )
    save_to_disk(
        path,
        samples.__getitem__,
        {"train": range(2)},
        backend=backend,
        pb_defs={"problem": problem},
    )

    assert _messages(path) == []


@pytest.mark.parametrize("backend", _BACKENDS)
def test_check_dataset_accepts_globals_of_variable_size(tmp_path, backend) -> None:
    samples = _transient_samples()
    for index, sample in enumerate(samples):
        sample.add_global("late", np.arange(2.0 + index), time=1.0)
        sample.add_global("text", "a" * (index + 1), time=0.0)
        sample.add_global("matrix", np.ones((2, 2 + index)), time=0.0)
    path = _write_dataset(tmp_path / "dataset", samples, backend)

    assert _messages(path) == []


def test_check_dataset_compares_dimensions_of_late_globals(tmp_path) -> None:
    """The other backends refuse to write them."""
    samples = _transient_samples()
    samples[0].add_global("late", np.arange(4.0), time=1.0)
    samples[1].add_global("late", np.ones((2, 2)), time=1.0)
    path = _write_dataset(tmp_path / "dataset", samples, "cgns")

    assert [m[:2] for m in _messages(path)] == [
        ("GLOBAL_SHAPE_MISMATCH", "global/late")
    ]


def _problem_dataset(path: Path, samples: list[Sample], backend: str) -> Path:
    """Write samples with a problem definition named ``problem``."""
    problem = ProblemDefinition(
        input_features=["Global/x"],
        output_features=["Global/y"],
        train_split={"train": "all"},
        test_split={"test": "all"},
    )
    save_to_disk(
        path,
        samples.__getitem__,
        {"train": range(len(samples)), "test": [0]},
        backend=backend,
        pb_defs={"problem": problem},
    )
    return path


def _problem_samples(n: int) -> list[Sample]:
    samples = [Sample() for _ in range(n)]
    for index, sample in enumerate(samples):
        sample.add_global("x", 1.0 + index)
        sample.add_global("y", 2.0 + index)
    return samples


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", ["x", "y"])
def test_check_dataset_reports_problem_feature_absent_from_a_sample(
    tmp_path, backend, name
) -> None:
    samples = _problem_samples(3)
    samples[2].del_global(name)
    path = _problem_dataset(tmp_path / "dataset", samples, backend)

    errors = [
        (m.code, m.location)
        for m in check_dataset(path, show_progress=False).messages
        if m.severity == "error"
    ]
    assert errors == [
        (
            "PB_DEF_FEATURE_READ_ERROR",
            f"problem_definitions/problem/train_split/train[2] Global/{name}",
        )
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_check_dataset_accepts_missing_test_outputs_in_strict_mode(
    tmp_path, backend, capsys
) -> None:
    """Hidden test outputs pass --strict on every backend."""
    problem = ProblemDefinition(
        input_features=["Global/x"],
        output_features=["Global/y"],
        train_split={"fit": "all"},
        test_split={"holdout": "all"},
    )

    def sample_constructor(identifier: tuple[str, int]) -> Sample:
        split, index = identifier
        sample = Sample()
        sample.add_global("x", 1.0 + index)
        if split == "fit":
            sample.add_global("y", 2.0 + index)
        return sample

    path = tmp_path / "dataset"
    save_to_disk(
        path,
        sample_constructor,
        {
            "fit": [("fit", i) for i in range(2)],
            "holdout": [("holdout", i) for i in range(2)],
        },
        backend=backend,
        pb_defs={"problem": problem},
    )

    assert main([str(path), "--strict"]) == 0
    capsys.readouterr()


@pytest.mark.parametrize("backend", _BACKENDS)
def test_check_dataset_validates_present_test_outputs(tmp_path, backend) -> None:
    """Present test outputs are still checked for invalid values."""
    samples = _problem_samples(3)
    samples[0].add_global("y", np.nan, time=0.0)
    problem = ProblemDefinition(
        input_features=["Global/x"],
        output_features=["Global/y"],
        train_split={"train": "all"},
        test_split={"test": "all"},
    )
    path = tmp_path / "dataset"
    save_to_disk(
        path,
        samples.__getitem__,
        {"train": [0, 1], "test": [0]},
        backend=backend,
        pb_defs={"problem": problem},
    )

    messages = check_dataset(path, show_progress=False).messages
    assert any(
        msg.code == "INVALID_DATA_VALUE A" and msg.location == "test[0][0.0] global/y"
        for msg in messages
    )
    assert not any(msg.code.startswith("PB_DEF_") for msg in messages)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("empty", [0, 1])
def test_check_dataset_accepts_empty_sample(tmp_path, backend, empty) -> None:
    samples = _problem_samples(3)
    samples[empty] = Sample()
    path = _problem_dataset(tmp_path / "dataset", samples, backend)

    assert not check_dataset(path, show_progress=False).has_errors()


def test_check_dataset_reports_cgns_sample_without_mesh(tmp_path) -> None:
    samples = [*_transient_samples(), Sample()]
    path = _write_dataset(tmp_path / "dataset", samples, "cgns")
    # Nothing tells an empty sample from one that lost its directory of meshes
    empty = ("MISSING_MESH", "train[2]")
    assert [m[:2] for m in _messages(path)] == [empty]
    assert not check_dataset(path, show_progress=False).has_errors()

    for mesh in (path / "data/train/sample_000000001/meshes").iterdir():
        mesh.unlink()
    assert [
        (m.severity, m.code, m.location)
        for m in check_dataset(path, show_progress=False).messages
        if m.code != "DUPLICATED_DATA"
    ] == [("error", "MISSING_MESH", "train[1]"), ("warning", *empty)]


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_check_dataset_reports_missing_last_sample(tmp_path, backend) -> None:
    path = _write_dataset(tmp_path / "dataset", _transient_samples(), backend)
    shutil.rmtree(path / "data/train/sample_000000001")

    assert [m[:2] for m in _messages(path)] == [("SPLIT_COUNT_MISMATCH", "train")]


def test_main_unknown_problem_definition_without_any(tmp_path, capsys) -> None:
    path = _write_dataset(tmp_path / "dataset", _transient_samples(), "cgns")

    assert main([str(path), "--problem-definition", "ghost"]) == 1
    assert "PB_DEF_UNKNOWN problem_definitions/ghost" in capsys.readouterr().out


def _samples_with_zeros() -> list[Sample]:
    """Samples with zero, empty, scalar and text features, stored by sample."""
    samples = _transient_samples()
    for index, sample in enumerate(samples):
        for time in (0.0, 1.0, 2.0):
            zeros = np.zeros(3) if index == 0 else np.array([0.0, 0.0, time])
            sample.add_field("zeros", zeros, zone="Zone", base="Base", time=time)
            sample.add_global("scalar", float(index), time=time)
            sample.add_global("text", f"text {index}", time=time)
    return samples


def test_check_dataset_accepts_zero_chunks(tmp_path) -> None:
    path = _write_dataset(tmp_path / "dataset", _samples_with_zeros(), "zarr")

    zeros = path / "data/train/sample_000000000/Base__Zone__VertexFields__zeros"
    assert (zeros / "c" / "0").is_file()
    assert _messages(path) == []


@pytest.mark.parametrize("num_proc", [1, 2])
def test_check_dataset_reports_missing_chunk(tmp_path, num_proc) -> None:
    samples = _samples_with_zeros()
    path = tmp_path / "dataset"
    ids = {"train": [0, 1], "test": [1, 0]}
    save_to_disk(path, samples.__getitem__, ids, backend="zarr", num_proc=num_proc)
    (path / "data/test/sample_000000001/Global__varying/c/0").unlink()

    errors = [
        (m.code, m.location, m.message)
        for m in check_dataset(path, show_progress=False).messages
        if m.severity == "error"
    ]

    assert errors == [
        (
            "MISSING_CHUNK",
            "test[1] Global/varying",
            "1 of 1 zarr chunks are missing, please copy or download the dataset again",
        )
    ]
    assert main([str(path), "--split", "test"]) == 1
    assert main([str(path), "--split", "train"]) == 0


def test_check_dataset_accepts_empty_zarr_array(tmp_path) -> None:
    """An array without element has no chunk."""
    samples = _transient_samples()
    samples[0].add_global("empty", np.zeros(0), time=0.0)
    samples[1].add_global("empty", np.ones(2), time=0.0)
    path = _write_dataset(tmp_path / "dataset", samples, "zarr")

    assert "MISSING_CHUNK" not in _codes(path)


def test_check_dataset_accepts_zero_chunks_missing_from_old_datasets(tmp_path) -> None:
    """Before the ``plaid_all_chunks`` attribute, zero chunks were not written."""
    path = _write_dataset(tmp_path / "dataset", _samples_with_zeros(), "zarr")
    for metadata_path in path.glob("data/*/*/*/zarr.json"):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        del metadata["attributes"]["plaid_all_chunks"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    zeros = path / "data/train/sample_000000000/Base__Zone__VertexFields__zeros"
    (zeros / "c" / "0").unlink()

    assert _messages(path) == []
