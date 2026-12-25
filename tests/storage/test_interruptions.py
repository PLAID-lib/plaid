"""Interrupted writes: nothing is lost, and nothing incomplete looks complete."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import plaid.storage.reader as storage_reader
import plaid.storage.writer as storage_writer
from plaid.containers.sample import Sample
from plaid.infos import Infos
from plaid.storage import init_from_disk, save_to_disk
from plaid.storage.registry import get_backend

BACKENDS = ["cgns", "zarr", "hf_datasets"]

# Killed while the third of four samples is written: ``zarr`` and ``hf_datasets`` first
# read all samples once to build the schemas.
KILLED_WRITE = """
import os, sys
from plaid import Sample
from plaid.storage import save_to_disk

path, backend = sys.argv[1:]
calls = []

def constructor(index):
    calls.append(index)
    if len(calls) == (3 if backend == "cgns" else 7):
        os._exit(9)
    sample = Sample()
    sample.add_global("value", float(index))
    return sample

if __name__ == "__main__":
    save_to_disk(path, constructor, {"train": [0, 1, 2, 3]}, backend=backend)
"""


def _sample(value: float) -> Sample:
    sample = Sample()
    sample.add_global("value", float(value))
    return sample


def _values(path: Path, splits: list[str] | None = None) -> dict[str, list[float]]:
    datasets, converters = init_from_disk(path, splits)
    return {
        split: [
            float(converter.to_plaid(datasets[split], i).get_global("value"))
            for i in range(len(datasets[split]))
        ]
        for split, converter in converters.items()
    }


# ------------------------------------------------------
# Datasets
# ------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_killed_first_write_does_not_load(tmp_path, backend):
    script = tmp_path / "write.py"
    script.write_text(KILLED_WRITE)
    path = tmp_path / "ds"
    env = {**os.environ, "TMPDIR": str(tmp_path), "HF_HUB_OFFLINE": "1"}
    process = subprocess.run([sys.executable, script, path, backend], env=env)
    assert process.returncode == 9
    assert path.is_dir()

    with pytest.raises(FileNotFoundError, match="incomplete.*interrupted"):
        init_from_disk(path)

    save_to_disk(path, _sample, {"train": [0, 1]}, backend=backend, overwrite=True)
    assert _values(path) == {"train": [0.0, 1.0]}


@pytest.mark.parametrize("backend", BACKENDS)
def test_infos_are_written_last(tmp_path, monkeypatch, backend):
    """Interrupted just before ``infos.yaml``, all the rest is there."""
    complete, interrupted = tmp_path / "complete", tmp_path / "interrupted"
    save_to_disk(complete, _sample, {"train": [0, 1]}, backend=backend)

    def interrupt(folder, _):
        shutil.copytree(folder, interrupted)
        raise KeyboardInterrupt

    monkeypatch.setattr(storage_writer, "save_infos_to_disk", interrupt)
    with pytest.raises(KeyboardInterrupt):
        save_to_disk(tmp_path / "ds", _sample, {"train": [0, 1]}, backend=backend)

    names = {p.name for p in complete.iterdir()}
    assert {p.name for p in interrupted.iterdir()} == names - {"infos.yaml"}
    with pytest.raises(FileNotFoundError, match="incomplete.*interrupted"):
        init_from_disk(interrupted)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("existing", ["", "ds", "parent", "parent/ds"])
@pytest.mark.parametrize("nested", [False, True])
def test_failed_first_write_is_removed(tmp_path, backend, existing, nested):
    """Only what was created is removed, and a retry works without ``overwrite``."""
    path = tmp_path / ("parent/ds" if nested else "ds")
    (tmp_path / existing).mkdir(parents=True, exist_ok=True)
    (tmp_path / "other").write_text("kept")
    before = sorted(tmp_path.rglob("*"))
    calls = []

    def failing(index):
        calls.append(index)
        if len(calls) == (2 if backend == "cgns" else 4):
            raise RuntimeError("cannot build the sample")
        return _sample(index)

    # ``datasets`` wraps the exceptions of the generator.
    with pytest.raises(Exception, match="cannot build|generating the dataset"):
        save_to_disk(path, failing, {"train": [0, 1]}, backend=backend)
    assert sorted(tmp_path.rglob("*")) == before

    save_to_disk(path, _sample, {"train": [0, 1]}, backend=backend)
    assert _values(path) == {"train": [0.0, 1.0]}


@pytest.mark.parametrize("backend", BACKENDS)
def test_failed_first_write_keeps_other_files(tmp_path, backend):
    """A file added meanwhile is kept, only the incomplete dataset is removed."""
    path = tmp_path / "ds"

    def failing(_index):
        path.mkdir(exist_ok=True)
        (path / "notes.txt").write_text("kept")
        raise ValueError("cannot build the sample")

    with pytest.raises(ValueError, match="cannot build"):
        save_to_disk(path, failing, {"train": [0, 1]}, backend=backend)
    assert [p.name for p in path.iterdir()] == ["notes.txt"]


# ``cgns`` creates its folder before the first sample, so another writer is refused.
@pytest.mark.parametrize("backend", ["zarr", "hf_datasets"])
def test_failed_first_write_keeps_dataset_of_another_writer(tmp_path, backend):
    path = tmp_path / "ds"

    def failing(_index):
        save_to_disk(path, _sample, {"train": [0, 1]}, backend=backend)
        raise ValueError("cannot build the sample")

    with pytest.raises(ValueError, match="cannot build"):
        save_to_disk(path, failing, {"train": [0, 1]}, backend=backend)
    assert _values(path) == {"train": [0.0, 1.0]}


def test_download_writes_infos_last(tmp_path, monkeypatch):
    path = tmp_path / "ds"
    infos = Infos(
        owner="o", license="l", num_samples={"train": 1}, storage_backend="cgns"
    )
    monkeypatch.setattr(storage_reader, "load_infos_from_hub", lambda _: infos)
    monkeypatch.setattr(
        storage_reader, "load_problem_definitions_from_hub", lambda _: {"pb": None}
    )
    monkeypatch.setattr(
        get_backend("cgns"),
        "download_from_hub",
        lambda _, folder, *__: (folder / "data").mkdir(parents=True),
    )

    def interrupt(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(storage_reader, "save_problem_definitions_to_disk", interrupt)
    with pytest.raises(KeyboardInterrupt):
        storage_reader.download_from_hub("org/ds", path)

    with pytest.raises(FileNotFoundError, match="incomplete.*interrupted"):
        init_from_disk(path)


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_interrupted_split_addition_keeps_existing_splits(tmp_path, backend):
    path = tmp_path / "ds"
    save_to_disk(path, _sample, {"train": [0, 1]}, backend=backend)
    schema = {} if backend == "cgns" else {"Global/value": {}}

    def interrupted():
        yield _sample(2)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        get_backend(backend).generate_to_disk(path, {"new": interrupted}, schema)

    assert _values(path, ["train"]) == {"train": [0.0, 1.0]}
    with pytest.raises(KeyError, match=r"\['new'\].*infos.yaml"):
        init_from_disk(path)


# ------------------------------------------------------
# Samples
# ------------------------------------------------------


@pytest.mark.parametrize("done", [False, True])
@pytest.mark.parametrize("step", [0, 1])
def test_interrupted_sample_overwrite(tmp_path, monkeypatch, step, done):
    """Interrupted before or after each of the two renames."""
    path = tmp_path / "sample"
    _sample(1).save_to_dir(path)
    rename = Path.rename
    calls = []

    def interrupted_rename(source, target):
        calls.append(source)
        if len(calls) != step + 1:
            return rename(source, target)
        if done:
            rename(source, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "rename", interrupted_rename)
    with pytest.raises(KeyboardInterrupt):
        _sample(2).save_to_dir(path, overwrite=True)

    expected = 2.0 if step == 1 and done else 1.0
    assert Sample.load_from_dir(path).get_global("value") == expected


def test_sample_overwrite_killed_between_renames(tmp_path):
    path = tmp_path / "sample"
    _sample(1).save_to_dir(path)
    script = tmp_path / "write.py"
    script.write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "from plaid import Sample\n"
        "rename = Path.rename\n"
        "def killed(source, target):\n"
        "    rename(source, target)\n"
        "    os._exit(9)\n"
        "Path.rename = killed\n"
        "Sample().save_to_dir(sys.argv[1], overwrite=True)\n"
    )
    assert subprocess.run([sys.executable, script, path]).returncode == 9

    (kept,) = tmp_path.glob(".sample_*-old")
    assert Sample.load_from_dir(kept).get_global("value") == 1.0


def test_sample_overwrite_follows_link(tmp_path):
    target = tmp_path / "target"
    _sample(1).save_to_dir(target)
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("links are not allowed")

    _sample(2).save_to_dir(link, overwrite=True)

    assert link.is_symlink()
    assert Sample.load_from_dir(target).get_global("value") == 2
    assert sorted(path.name for path in tmp_path.iterdir()) == ["link", "target"]


def test_sample_overwrite_gives_backup_if_restoring_fails(
    tmp_path, monkeypatch, caplog
):
    path = tmp_path / "sample"
    _sample(1).save_to_dir(path)
    rename = Path.rename

    def failing_rename(source, target):
        if Path(target) == path:
            raise OSError("cannot rename")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(OSError, match="cannot rename"):
        _sample(2).save_to_dir(path, overwrite=True)

    (kept,) = tmp_path.iterdir()
    assert Sample.load_from_dir(kept).get_global("value") == 1.0
    assert str(kept) in caplog.text


def test_sample_overwrite_survives_failed_cleanup(tmp_path, monkeypatch, caplog):
    path = tmp_path / "sample"
    _sample(1).save_to_dir(path)
    rmtree = shutil.rmtree

    def failing_rmtree(target, *args, **kwargs):
        if str(target).endswith("-old"):
            raise OSError("busy")
        return rmtree(target, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", failing_rmtree)
    _sample(2).save_to_dir(path, overwrite=True)

    assert Sample.load_from_dir(path).get_global("value") == 2.0
    assert "Cannot remove the previous sample" in caplog.text


def test_missing_dataset_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="No PLAID dataset in .*absent"):
        init_from_disk(tmp_path / "absent")
