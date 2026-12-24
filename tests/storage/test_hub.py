"""Push, streaming and example download against a simulated Hub: a local folder."""

import os
import shutil
import time
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.utils import filter_repo_objects

import plaid.storage.cgns.reader as cgns_reader
import plaid.storage.common.reader as common_reader
import plaid.storage.common.writer as common_writer
import plaid.storage.zarr.reader as zarr_reader
from plaid import downloadable_examples
from plaid.containers.sample import Sample
from plaid.storage import (
    download_from_hub,
    init_from_disk,
    init_streaming_from_hub,
    push_to_hub,
    save_to_disk,
)
from plaid.storage.hf_datasets import HFBackend


def _sample(index, *, extra=False):
    sample = Sample()
    sample.init_base(2, 2, "Base", time=0.0)
    sample.init_zone(np.array([[3, 1, 0]]), zone="Zone", time=0.0)
    sample.add_global("index", index, time=0.0)
    if extra:
        sample.add_global("extra", index, time=0.0)
    return sample


def _extra_sample(index):
    return _sample(index, extra=True)


def _files(folder):
    return {
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file()
    }


class _Hub:
    """Repository stored in a folder, with the ``HfApi`` methods used by plaid."""

    def __init__(self, repo):
        self.repo = repo
        self.commits = []
        self.api = create_autospec(HfApi, instance=True)
        for name in (
            "create_repo",
            "list_repo_files",
            "upload_folder",
            "upload_file",
            "create_commit",
        ):
            getattr(self.api, name).side_effect = getattr(self, name)

    def create_repo(self, repo_id, **_):  # noqa: ARG002
        self.repo.mkdir(exist_ok=True)

    def list_repo_files(self, repo_id, **_):
        if not self.repo.exists():
            raise RepositoryNotFoundError(repo_id, response=MagicMock())
        return sorted(_files(self.repo))

    def _add(self, path_in_repo, content):
        target = self.repo / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    def upload_folder(
        self,
        *,
        folder_path,
        path_in_repo="",
        allow_patterns=None,
        ignore_patterns=None,
        **_,
    ):
        folder = Path(folder_path)
        if not folder.is_dir():
            raise ValueError(f"Provided path: '{folder}' is not a directory")
        for name in filter_repo_objects(
            _files(folder),
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        ):
            self._add(Path(path_in_repo) / name, (folder / name).read_bytes())
        self.commits.append(("upload_folder", path_in_repo))

    def upload_file(self, *, path_or_fileobj, path_in_repo, **_):
        if isinstance(path_or_fileobj, Path):
            content = path_or_fileobj.read_bytes()
        else:
            content = path_or_fileobj.read()
        self._add(path_in_repo, content)
        self.commits.append(("upload_file", path_in_repo))

    def create_commit(self, repo_id, operations, **_):  # noqa: ARG002
        added, deleted = [], []
        for operation in operations:
            if hasattr(operation, "path_or_fileobj"):
                with operation.as_file() as file:
                    self._add(operation.path_in_repo, file.read())
                added.append(operation.path_in_repo)
            else:
                assert not operation.is_folder
                (self.repo / operation.path_in_repo).unlink()
                deleted.append(operation.path_in_repo)
        self.commits.append(("create_commit", added, deleted))

    def snapshot_download(
        self, *, local_dir, allow_patterns=None, ignore_patterns=None, **_
    ):
        for name in filter_repo_objects(
            _files(self.repo),
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        ):
            target = Path(local_dir) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(self.repo / name, target)

    def hf_hub_download(self, *, filename, **_):
        if not (self.repo / filename).is_file():
            raise FileNotFoundError(f"404: {filename} is not on the Hub")
        return str(self.repo / filename)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    hub = _Hub(tmp_path / "hub")
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(common_writer, "HfApi", lambda: hub.api)
    monkeypatch.setattr(
        common_writer, "DatasetCard", create_autospec(common_writer.DatasetCard)
    )
    for module in (common_reader, cgns_reader, zarr_reader):
        monkeypatch.setattr(module, "snapshot_download", hub.snapshot_download)
        monkeypatch.setattr(
            module, "hf_hub_download", hub.hf_hub_download, raising=False
        )
    return hub


def _save(path, ids, backend, constructor=_sample):
    save_to_disk(path, constructor, ids, backend=backend, overwrite=True)
    return path


@pytest.mark.parametrize("backend", ["cgns", "zarr", "hf_datasets"])
def test_push_refuses_invalid_split_name(tmp_path, hub, backend):
    path = _save(tmp_path / "ds", {"train": [0, 1]}, backend)
    infos = path / "infos.yaml"  # as written by an older version
    infos.write_text(infos.read_text().replace("train:", "tr-x:"))

    with pytest.raises(ValueError, match="Invalid split name: 'tr-x'"):
        push_to_hub("org/ds", path)
    assert not hub.commits


# ------------------------------------------------------
# Streaming
# ------------------------------------------------------


@pytest.mark.usefixtures("hub")
@pytest.mark.parametrize("split_ids", [None, {"test": [1]}])
def test_cgns_streaming(tmp_path, split_ids):
    ids = {"train": [0, 1], "test": [2, 3]}
    push_to_hub("org/ds", _save(tmp_path / "ds", ids, "cgns"))

    datasets, converters = init_streaming_from_hub("org/ds", split_ids)

    values = {
        split: [
            int(converters[split].sample_to_plaid(raw).get_global("index", time=0.0))
            for raw in dataset
        ]
        for split, dataset in datasets.items()
    }
    assert values == (ids if split_ids is None else {"test": [3]})


# ------------------------------------------------------
# Stale samples
# ------------------------------------------------------

LARGE = {"train": [0, 1, 2], "test": [3], "old": [4, 5]}
SMALL = {"train": [0], "test": [3]}
# Neither the samples of the dataset, nor written by plaid.
FOREIGN = [
    "README.md",
    ".gitattributes",
    "other/sample_000000009/zarr.json",
    "data/notes.txt",
    "data/train/notes.txt",
    "data/train/sample_notes/a.txt",
    "nested/data/train/sample_000000009/zarr.json",
]


def _push_large(tmp_path, hub, backend):
    push_to_hub("org/ds", _save(tmp_path / "large", LARGE, backend))
    for name in FOREIGN:
        hub._add(name, b"mine")
    hub.commits.clear()


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_stale_samples_are_kept_with_a_warning(tmp_path, hub, backend, caplog):
    _push_large(tmp_path, hub, backend)
    before = _files(hub.repo)
    small = _save(tmp_path / "small", SMALL, backend)

    push_to_hub("org/ds", small)

    assert before <= _files(hub.repo)
    hub.api.create_commit.assert_not_called()
    (message,) = [r.getMessage() for r in caplog.records if "stale" in r.getMessage()]
    assert "data/train/sample_000000001" in message
    assert "data/old/sample_000000000" in message
    assert "delete_stale=True" in message
    assert "notes" not in message


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_delete_stale_only_deletes_stale_samples(tmp_path, hub, backend):
    _push_large(tmp_path, hub, backend)
    before = _files(hub.repo)
    small = _save(tmp_path / "small", SMALL, backend)

    push_to_hub("org/ds", small, delete_stale=True)

    deleted = before - _files(hub.repo)
    expected = {
        name
        for name in before - set(FOREIGN) - _files(small)
        if name.startswith("data/")
    }
    assert deleted == expected
    # The deletion is in the commit that declares the new number of samples.
    (commit,) = [c for c in hub.commits if c[0] == "create_commit"]
    assert commit[1] == ["infos.yaml"]
    assert set(commit[2]) == deleted
    assert ("upload_folder", "") in hub.commits[: hub.commits.index(commit)]

    # The result is the small dataset.
    for name in FOREIGN[3:6]:
        (hub.repo / name).unlink()
    download_from_hub("org/ds", tmp_path / "copy")
    datasets, _ = init_from_disk(tmp_path / "copy")
    assert {split: len(dataset) for split, dataset in datasets.items()} == {
        "train": 1,
        "test": 1,
    }


def _timed_sample(n_times, index):
    sample = Sample()
    for t in range(n_times):
        sample.init_base(2, 2, "Base", time=float(t))
        sample.add_global("index", 10 * n_times + index, time=float(t))
        if n_times > 2:
            sample.add_global("extra", index, time=float(t))
    return sample


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_push_never_mixes_the_files_of_a_sample(tmp_path, hub, backend):
    ids = {"train": [0, 1]}
    old, new = (
        _save(tmp_path / str(n), ids, backend, partial(_timed_sample, n))
        for n in (5, 2)
    )
    push_to_hub("org/ds", old)
    before = {name: (hub.repo / name).read_bytes() for name in _files(hub.repo)}
    hub.commits.clear()
    hub.api.create_repo.reset_mock()

    with pytest.raises(
        ValueError, match="data/train/sample_000000000.*delete_stale=True"
    ):
        push_to_hub("org/ds", new)

    assert not hub.commits
    hub.api.create_repo.assert_not_called()
    assert before == {name: (hub.repo / name).read_bytes() for name in _files(hub.repo)}

    push_to_hub("org/ds", new, delete_stale=True)
    download_from_hub("org/ds", tmp_path / "copy")
    assert _files(tmp_path / "copy" / "data") == _files(new / "data")
    datasets, converters = init_from_disk(tmp_path / "copy")
    for i in range(2):
        sample = converters["train"].to_plaid(datasets["train"], i)
        assert sample.get_all_time_values() == [0.0, 1.0]
        assert sample.get_global_names() == ["index"]
        assert sample.get_global("index", time=1.0) == 20 + i


def test_delete_stale_deletes_files_of_kept_samples(tmp_path, hub):
    push_to_hub(
        "org/ds", _save(tmp_path / "a", {"train": [0, 1]}, "zarr", _extra_sample)
    )
    push_to_hub(
        "org/ds", _save(tmp_path / "b", {"train": [0, 1]}, "zarr"), delete_stale=True
    )
    assert not [name for name in _files(hub.repo) if "extra" in name]


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
@pytest.mark.parametrize("delete_stale", [False, True])
def test_nothing_stale(tmp_path, hub, backend, delete_stale, caplog):
    path = _save(tmp_path / "ds", SMALL, backend)
    push_to_hub("org/ds", path, delete_stale=delete_stale)  # new repository
    push_to_hub("org/ds", path, delete_stale=delete_stale)
    hub.api.create_commit.assert_not_called()
    assert "stale" not in caplog.text


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_interrupted_upload_deletes_nothing(tmp_path, hub, backend):
    _push_large(tmp_path, hub, backend)
    before = _files(hub.repo)
    small = _save(tmp_path / "small", SMALL, backend)
    hub.api.upload_folder.side_effect = KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        push_to_hub("org/ds", small, delete_stale=True)

    assert _files(hub.repo) == before
    assert common_reader.load_infos_from_disk(hub.repo).num_samples == {
        split: len(ids) for split, ids in LARGE.items()
    }


@pytest.mark.parametrize("delete_stale", [False, True])
def test_listing_failure_stops_before_the_upload(tmp_path, hub, delete_stale):
    path = _save(tmp_path / "ds", SMALL, "cgns")
    hub.api.list_repo_files.side_effect = ConnectionError("offline")
    with pytest.raises(ConnectionError, match="offline"):
        push_to_hub("org/ds", path, delete_stale=delete_stale)
    assert not hub.commits


@pytest.mark.parametrize(
    "backend, selection",
    [
        ("cgns", {"split_ids": {"train": [0]}}),
        ("zarr", {"split_ids": {"train": [0]}}),
        ("zarr", {"features": ["Global/index"]}),
    ],
)
def test_delete_stale_refuses_a_partial_copy(tmp_path, hub, backend, selection):
    path = _save(tmp_path / "ds", {"train": [0, 1]}, backend, _extra_sample)
    push_to_hub("org/ds", path)
    download_from_hub("org/ds", tmp_path / "partial", **selection)
    before = _files(hub.repo)
    hub.commits.clear()

    with pytest.raises(ValueError, match="incomplete"):
        push_to_hub("org/ds", tmp_path / "partial", delete_stale=True)

    assert not hub.commits
    assert _files(hub.repo) == before


# ``datasets`` empties ``data/`` in its last commit, whatever the arguments.
@pytest.mark.parametrize(
    "name, delete_stale, allowed",
    [
        ("data/train-00001-of-00002.parquet", False, True),
        ("data/train-00000-of-00001-0123abcd.parquet", False, True),
        ("data/old-00000-of-00001.parquet", False, False),
        ("data/old-00000-of-00001.parquet", True, True),
        ("data/notes.txt", False, False),
        ("data/notes.txt", True, False),
        ("data/train/sample_000000000/zarr.json", True, False),
        ("README.md", False, True),
        ("other/notes.txt", False, True),
    ],
)
def test_hf_datasets_deletions(tmp_path, hub, monkeypatch, name, delete_stale, allowed):
    pushed = []
    monkeypatch.setattr(
        HFBackend, "push_local_to_hub", lambda *_, **__: pushed.append(True)
    )
    monkeypatch.setattr(HFBackend, "configure_dataset_card", lambda *_: None)
    path = _save(tmp_path / "ds", SMALL | {"train": [0, 1]}, "hf_datasets")
    hub._add(name, b"")

    if allowed:
        push_to_hub("org/ds", path, delete_stale=delete_stale)
        assert pushed
    else:
        with pytest.raises(ValueError, match=name):
            push_to_hub("org/ds", path, delete_stale=delete_stale)
        assert not pushed and not hub.commits


# ------------------------------------------------------
# Downloadable examples
# ------------------------------------------------------


def _die(*_):
    os._exit(3)


def _hang(*_):
    time.sleep(60)


def test_example_download_reports_the_error_of_its_process():
    # Refused by ``huggingface_hub`` before any request.
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="HFValidationError"):
        downloadable_examples._download_sample("not/a/repository")
    assert time.monotonic() - start < 60


def test_example_download_reports_the_death_of_its_process(monkeypatch):
    monkeypatch.setattr(downloadable_examples, "_load_first_sample", _die)
    with pytest.raises(RuntimeError, match="exit code 3"):
        downloadable_examples._download_sample("org/ds")


def test_example_download_stops_a_process_that_hangs(monkeypatch):
    monkeypatch.setattr(downloadable_examples, "_load_first_sample", _hang)
    monkeypatch.setattr(downloadable_examples, "_TIMEOUT", 1)
    with pytest.raises(TimeoutError, match="org/ds"):
        downloadable_examples._download_sample("org/ds")
