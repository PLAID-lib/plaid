"""Tests for the ParaView artifact service.

These tests only exercise the caching and file-layout logic. The real
``Sample.save_to_dir`` call is replaced by a fake service that writes fixture
CGNS files, so the tests do not depend on pyCGNS or a concrete PLAID sample.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from plaid.viewer.models import SampleRef
from plaid.viewer.services.paraview_artifact_service import (
    ParaviewArtifactService,
    _build_cache_key,
    _collect_time_values,
    _plaid_version,
    ensure_paraview_artifact,
)


class _FakeSample:
    def __init__(self, meshes_dir: Path, n_times: int) -> None:
        self._meshes_dir = meshes_dir
        self.features = type(
            "F", (), {"data": {float(i): None for i in range(n_times)}}
        )()

    def save_to_dir(
        self,
        path: Path,
        overwrite: bool = False,  # noqa: ARG002
        memory_safe: bool = False,  # noqa: ARG002
    ) -> None:
        meshes = Path(path) / "meshes"
        meshes.mkdir(parents=True, exist_ok=True)
        for i in range(len(self.features.data)):
            (meshes / f"mesh_{i:09d}.cgns").write_bytes(b"CGNS_FAKE")


class _FakeDatasetService:
    def __init__(self, n_times: int = 1) -> None:
        self._n_times = n_times

    def load_sample(self, ref: SampleRef):  # noqa: ARG002 - interface match
        return _FakeSample(Path("."), self._n_times)


@pytest.fixture
def ref() -> SampleRef:
    return SampleRef(dataset_id="ds", split="train", sample_id="0")


def test_ensure_artifact_single_timestep_creates_single_cgns(
    tmp_path: Path, ref: SampleRef
) -> None:
    service = ParaviewArtifactService(_FakeDatasetService(n_times=1), tmp_path)
    artifact = service.ensure_artifact(ref)
    assert artifact.created is True
    assert artifact.cgns_path.suffix == ".cgns"
    assert artifact.cgns_path.exists()


def test_ensure_artifact_does_not_precreate_root_or_its_meshes(
    tmp_path: Path, ref: SampleRef
) -> None:
    """The artifact root is created by ``save_to_dir``, not before it.

    Pre-creating it would take ``Sample.save_to_dir``'s overwrite path and log
    an "Existing ... directory has been reset." warning on every export.
    """
    states: list[tuple[bool, bool]] = []

    class RecordingSample(_FakeSample):
        def save_to_dir(
            self,
            path: Path,
            overwrite: bool = False,
            memory_safe: bool = False,
        ) -> None:
            target = Path(path)
            states.append((target.exists(), target.parent.is_dir()))
            super().save_to_dir(target, overwrite=overwrite, memory_safe=memory_safe)

    class RecordingService:
        def __init__(self) -> None:
            self.sample = RecordingSample(Path("."), 1)

        def load_sample(self, _ref: SampleRef) -> RecordingSample:
            return self.sample

    service = ParaviewArtifactService(RecordingService(), tmp_path)  # type: ignore[arg-type]
    artifact = service.ensure_artifact(ref)
    assert states == [(False, True)]

    # A stale partial root left by an interrupted export is removed before the
    # next save, so it is not reported as an overwritten directory either.
    artifact_root = artifact.cgns_path.parent
    (artifact_root / "metadata.json").unlink()
    stray = artifact_root / "stale"
    stray.write_text("partial")
    service.ensure_artifact(ref)
    assert states == [(False, True), (False, True)]
    assert not stray.exists()


def test_ensure_artifact_time_series_writes_series_sidecar(
    tmp_path: Path, ref: SampleRef
) -> None:
    service = ParaviewArtifactService(_FakeDatasetService(n_times=3), tmp_path)
    artifact = service.ensure_artifact(ref)
    assert artifact.cgns_path.name.endswith(".cgns.series")
    payload = json.loads(artifact.cgns_path.read_text())
    assert payload["file-series-version"] == "1.0"
    assert len(payload["files"]) == 3
    assert payload["files"][0]["time"] == 0.0
    # Each entry must reference an existing CGNS file relative to the
    # sidecar: CGNS files live in the ``meshes/`` subdirectory, so the
    # ``name`` field has to keep that prefix (regression: previously only
    # the file name was stored, which broke vtkFileSeriesReader).
    sidecar_dir = artifact.cgns_path.parent
    for entry in payload["files"]:
        assert entry["name"].startswith("meshes/"), entry
        assert (sidecar_dir / entry["name"]).is_file()


def test_ensure_artifact_is_idempotent(tmp_path: Path, ref: SampleRef) -> None:
    service = ParaviewArtifactService(_FakeDatasetService(), tmp_path)
    first = service.ensure_artifact(ref)
    assert first.created is True
    second = service.ensure_artifact(ref)
    assert second.created is False
    assert second.artifact_id == first.artifact_id


def test_force_recreates_artifact(tmp_path: Path, ref: SampleRef) -> None:
    service = ParaviewArtifactService(_FakeDatasetService(), tmp_path)
    first = service.ensure_artifact(ref)
    second = service.ensure_artifact(ref, force=True)
    assert second.created is True
    assert second.artifact_id == first.artifact_id  # cache key is deterministic


def test_ensure_artifact_evicts_previous_artifact(tmp_path: Path) -> None:
    """The cache keeps at most one artifact on disk."""
    service = ParaviewArtifactService(_FakeDatasetService(), tmp_path)
    ref_a = SampleRef(dataset_id="ds", split="train", sample_id="0")
    ref_b = SampleRef(dataset_id="ds", split="train", sample_id="1")

    first = service.ensure_artifact(ref_a)
    first_root = first.cgns_path.parent
    assert first_root.exists()

    second = service.ensure_artifact(ref_b)
    second_root = second.cgns_path.parent
    assert second_root.exists()
    assert not first_root.exists()
    # The by-id lookup only exposes the current artifact.
    with pytest.raises(KeyError):
        service.get(first.artifact_id)
    assert service.get(second.artifact_id) is second


def test_cache_key_is_deterministic(ref: SampleRef) -> None:
    key_a = _build_cache_key(ref, export_version="1")
    key_b = _build_cache_key(ref, export_version="1")
    assert key_a == key_b
    key_c = _build_cache_key(ref, export_version="2")
    assert key_c != key_a
    key_d = _build_cache_key(ref, export_version="1", extra={"preset": "a"})
    assert key_d != key_a


def test_get_unknown_artifact_raises(tmp_path: Path) -> None:
    service = ParaviewArtifactService(_FakeDatasetService(), tmp_path)
    with pytest.raises(KeyError):
        service.get("unknown")


def test_get_returns_created_artifact(tmp_path: Path, ref: SampleRef) -> None:
    service = ParaviewArtifactService(_FakeDatasetService(), tmp_path)
    artifact = service.ensure_artifact(ref)
    assert service.get(artifact.artifact_id) is artifact


def test_collect_time_values_empty() -> None:
    assert (
        _collect_time_values(
            types.SimpleNamespace(features=types.SimpleNamespace(data={}))
        )
        == []
    )
    assert _collect_time_values(types.SimpleNamespace(data={2: None, 1: None})) == [
        1.0,
        2.0,
    ]


def test_ensure_artifact_raises_when_sample_writes_no_cgns(
    tmp_path: Path, ref: SampleRef
) -> None:
    class EmptySample:
        features = types.SimpleNamespace(data={0.0: None})

        def save_to_dir(self, path: Path, overwrite: bool = False) -> None:  # noqa: ARG002
            (Path(path) / "meshes").mkdir(parents=True, exist_ok=True)

    class EmptyService:
        def load_sample(self, _ref: SampleRef):
            return EmptySample()

    service = ParaviewArtifactService(EmptyService(), tmp_path)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="produced no CGNS"):
        service.ensure_artifact(ref)


def test_functional_wrapper_creates_artifact(tmp_path: Path, ref: SampleRef) -> None:
    artifact = ensure_paraview_artifact(
        ref,
        cache_dir=tmp_path,
        dataset_service=_FakeDatasetService(),  # type: ignore[arg-type]
    )
    assert artifact.cgns_path.exists()


def test_plaid_version_known(monkeypatch: pytest.MonkeyPatch) -> None:
    import plaid.version

    monkeypatch.setattr(plaid.version, "__version__", "1.2.3")
    assert _plaid_version() == "1.2.3"


def test_plaid_version_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import plaid.version

    # ``plaid.version`` falls back to "None" when ``_version.py`` is missing.
    monkeypatch.setattr(plaid.version, "__version__", "None")
    assert _plaid_version() == "unknown"


@pytest.mark.parametrize("part", ["dataset_id", "split", "sample_id"])
@pytest.mark.parametrize("absolute", [False, True])
def test_artifacts_never_leave_the_cache(
    tmp_path: Path, part: str, absolute: bool
) -> None:
    """Reference parts are identifiers, never filesystem locations."""
    cache = tmp_path / "cache"
    outside = tmp_path / "outside"
    value = str(outside) if absolute else "../../../../outside"
    ref = SampleRef(**{"dataset_id": "ds", "split": "s", "sample_id": "0", part: value})
    artifact = ParaviewArtifactService(_FakeDatasetService(), cache).ensure_artifact(
        ref
    )
    assert artifact.cgns_path.resolve().is_relative_to(cache.resolve())
    assert [path.name for path in tmp_path.iterdir()] == ["cache"]


def test_artifact_depends_on_datasets_root(tmp_path: Path, ref: SampleRef) -> None:
    """Datasets with the same name under two roots get distinct artifacts."""
    dataset_service = _FakeDatasetService()
    dataset_service.datasets_root = tmp_path / "a"
    service = ParaviewArtifactService(dataset_service, tmp_path / "cache")
    first = service.ensure_artifact(ref)
    dataset_service.datasets_root = tmp_path / "b"
    second = service.ensure_artifact(ref)
    assert second.created is True
    assert second.artifact_id != first.artifact_id
