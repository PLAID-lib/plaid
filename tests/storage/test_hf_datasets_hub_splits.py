"""Splits of a ``hf_datasets`` repository whose names start with each other."""

import shutil
from types import SimpleNamespace

import pytest
from datasets import Dataset

import plaid.storage.hf_datasets.reader as hf_datasets_reader
from plaid.storage.hf_datasets import HFBackend

# Split names -> shards, as sample values: ``test`` has several shards, with 1 or 2 samples.
SPLITS = {
    "train": [[0]],
    "train_1": [[10, 11]],
    "test": [[20, 21], [22]],
    "test_ood": [[30], [31, 32]],
    "test.v2": [[40]],
}


def _fill_hub(hub, splits, suffix=""):
    """Write the shards and the card with the names used by ``push_to_hub``."""
    card = ["---", "configs:", "- config_name: default", "  data_files:"]
    for name, shards in splits.items():
        card += [f"  - split: {name}", f"    path: data/{name}-*"]
        for i, values in enumerate(shards):
            file = f"{name}-{i:05d}-of-{len(shards):05d}{suffix}.parquet"
            Dataset.from_dict({"x": values}).to_parquet(hub / "data" / file)
    (hub / "README.md").write_text("\n".join([*card, "---", ""]), encoding="utf-8")


def _values(splits):
    return {name: sum(shards, []) for name, shards in splits.items()}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Serve ``tmp_path / "hub"`` as a Hub repository."""
    hub = tmp_path / "hub"
    (hub / "data").mkdir(parents=True)

    def snapshot_download(*, local_dir, **_):
        shutil.copytree(hub / "data", f"{local_dir}/data")

    monkeypatch.setattr(hf_datasets_reader, "snapshot_download", snapshot_download)
    return hub


def _download(path, monkeypatch, splits, split_ids=None):
    infos = SimpleNamespace(num_samples={k: len(v) for k, v in _values(splits).items()})
    monkeypatch.setattr(hf_datasets_reader, "load_infos_from_hub", lambda **_: infos)
    HFBackend.download_from_hub("org/ds", path, split_ids=split_ids)
    datasetdict = HFBackend.init_from_disk(path)
    return {name: list(dataset["x"]) for name, dataset in datasetdict.items()}


@pytest.mark.parametrize("suffix", ["", "-0123456789abcdef"])
def test_download_keeps_splits_apart(tmp_path, hub, monkeypatch, suffix):
    # Old versions of ``datasets`` end the name of a shard with a hash.
    _fill_hub(hub, SPLITS, suffix)
    assert _download(tmp_path / "ds", monkeypatch, SPLITS) == _values(SPLITS)


def test_download_with_split_ids_keeps_splits_apart(tmp_path, hub, monkeypatch):
    # This backend ignores ``split_ids``: every split is complete.
    _fill_hub(hub, SPLITS)
    downloaded = _download(
        tmp_path / "ds", monkeypatch, SPLITS, split_ids={"test": [0]}
    )
    assert downloaded == _values(SPLITS)


def test_download_ignores_split_with_dash(tmp_path, hub, monkeypatch):
    # ``datasets`` refuses such a name, but other tools can upload the file.
    _fill_hub(hub, SPLITS | {"test-ood": [[50]]})
    assert _download(tmp_path / "ds", monkeypatch, SPLITS) == _values(SPLITS)


def test_streaming_keeps_splits_apart(hub, monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    _fill_hub(hub, SPLITS)
    # ``load_dataset`` reads the card of a local folder as the one of a repository.
    streamed = HFBackend.init_datasetdict_streaming_from_hub(str(hub))
    assert {k: [row["x"] for row in v] for k, v in streamed.items()} == _values(SPLITS)
