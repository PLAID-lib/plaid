"""Zarr dataset reader module.

This module provides functionality for reading and streaming datasets stored in Zarr format
for the PLAID library. It includes utilities for loading datasets from local disk or
streaming directly from Hugging Face Hub, with support for selective loading of splits
and features.

Key features:
- Local dataset loading from disk
- Streaming datasets from Hugging Face Hub
- Selective loading of splits and features
- ZarrDataset class for convenient data access
"""

import glob
import json
import logging
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import fsspec
import yaml
import zarr
import zarr.errors
from datasets import IterableDataset
from datasets.splits import NamedSplit
from huggingface_hub import hf_hub_download, hf_hub_url, snapshot_download
from huggingface_hub.utils import build_hf_headers
from zarr.core.buffer import Buffer, BufferPrototype
from zarr.storage import FsspecStore, LocalStore

from plaid.storage.common.bridge import flatten_path, unflatten_path
from plaid.storage.common.reader import load_infos_from_hub
from plaid.storage.common.writer import prepare_folder
from plaid.utils.cgns_helper import update_features_for_CGNS_compatibility

logger = logging.getLogger(__name__)


# ------------------------------------------------------
# Classes and functions
# ------------------------------------------------------


def _check_lost_chunk(metadata: bytes, feature: str, path: str | Path) -> None:
    """Fail if a missing chunk was written, instead of letting zarr read zeros.

    Args:
        metadata (bytes): Content of the ``zarr.json`` of the array.
        feature (str): Feature stored in the array.
        path (Union[str, Path]): Path of the missing chunk.

    Raises:
        FileNotFoundError: If all the chunks of the array were written. Old versions of
            plaid did not write the chunks full of zeros.
    """
    if json.loads(metadata).get("attributes", {}).get("plaid_all_chunks"):
        raise FileNotFoundError(
            f"Feature '{feature}' is incomplete, its zarr chunk {path} is missing. "
            "Please copy or download the dataset again"
        )


# Checking in the stores costs nothing as long as no chunk is missing.
class _LocalStore(LocalStore):
    """Store of a split, which refuses to read the arrays that lost a chunk."""

    features_by_key: dict[str, str] = {}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Recently opened arrays of old datasets, where missing chunks are normal:
        # reading their metadata again takes up to 10% of the reading time.
        self._unmarked: set[str] = set()

    def get_sync(self, key: str, **kwargs: Any) -> Buffer | None:
        value = super().get_sync(key, **kwargs)
        self._check(key, value)
        return value

    async def get(self, key: str, *args: Any, **kwargs: Any) -> Buffer | None:
        value = await super().get(key, *args, **kwargs)
        self._check(key, value)
        return value

    def _check(self, key: str, value: Buffer | None) -> None:
        if value is not None:
            if key.endswith("/zarr.json") and b"plaid_all_chunks" not in (
                value.to_bytes()
            ):
                if len(self._unmarked) > 10_000:
                    self._unmarked.clear()
                self._unmarked.add(key.removesuffix("/zarr.json"))
            return
        # Chunks are named <sample>/<feature>/c[/<index>...]
        parts = key.split("/")
        array = "/".join(parts[:2])
        if parts[2:3] == ["c"] and array not in self._unmarked:
            _check_lost_chunk(
                (self.root / array / "zarr.json").read_bytes(),
                self.features_by_key.get(parts[1], unflatten_path(parts[1])),
                self.root / key,
            )


class _RemoteArrayStore(FsspecStore):
    """Store of one array, which refuses to read it if it lost a chunk."""

    async def get(
        self, key: str, prototype: BufferPrototype, *args: Any, **kwargs: Any
    ) -> Buffer | None:
        value = await super().get(key, prototype, *args, **kwargs)
        if value is None and key.split("/")[0] == "c":
            metadata = await super().get("zarr.json", prototype)
            if metadata is not None:
                feature = unflatten_path(self.path.split("/")[-1])
                _check_lost_chunk(metadata.to_bytes(), feature, f"{self.path}/{key}")
        return value


class ZarrDataset:
    """A dataset class for accessing Zarr-stored data.

    This class provides a convenient interface for accessing samples stored in Zarr format.
    It wraps a Zarr group and provides dictionary-like access to samples, along with
    additional metadata fields.
    """

    def __init__(
        self,
        zarr_group: zarr.Group,
        path: str | Path,
        features: Iterable[str] = (),
    ) -> None:
        """Initialize a :class:`ZarrDataset`.

        Args:
            zarr_group (zarr.Group): The underlying Zarr group containing the data.
            path (Union[str, Path]): Path to the dataset root (local directory or remote
                identifier). Stored on the instance as ``self.path``.
            features (Iterable[str]): Known feature paths, needed to recover names
                that contain ``__`` from their Zarr key.
        """
        self.zarr_group = zarr_group
        self.path = path
        self._features_by_key = {flatten_path(feat): feat for feat in features}
        if isinstance(zarr_group.store, _LocalStore):
            zarr_group.store.features_by_key = self._features_by_key

        if isinstance(zarr_group.store, LocalStore):
            # Much faster than opening every group.
            with os.scandir(zarr_group.store.root / zarr_group.path) as entries:
                names = [entry.name for entry in entries if entry.is_dir()]
        else:
            names = zarr_group.group_keys()
        self.ids = sorted(
            int(name.removeprefix("sample_"))
            for name in names
            if name.startswith("sample_")
        )

    def feature_path(self, key: str) -> str:
        """Return the feature path stored under a Zarr key.

        Args:
            key (str): Name of a Zarr array.

        Returns:
            str: The feature path, guessed from the key if it is not a known feature.
        """
        return self._features_by_key.get(key, unflatten_path(key))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over all samples in the dataset.

        Yields:
            dict[str, Any]: Dictionary containing sample data.
        """
        for idx in self.ids:
            yield self[idx]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get a sample by index.

        Args:
            idx: Sample index.

        Returns:
            dict[str, Any]: Dictionary containing sample data.
        """
        zarr_sample = self.zarr_group[f"sample_{idx:09d}"]
        assert isinstance(zarr_sample, zarr.Group)
        return {self.feature_path(key): arr for key, arr in zarr_sample.arrays()}

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.ids)

    def __repr__(self) -> str:
        """String representation of the dataset.

        Returns:
            str: String representation.
        """
        return f"<ZarrDataset {repr(self.zarr_group)} | ids={self.ids}>"


def _zarr_patterns(
    repo_id: str,
    split_ids: dict[str, Iterable[int]] | None = None,
    features: list[str] | None = None,
):
    """Generates allow and ignore patterns for Zarr dataset downloading.

    Args:
        repo_id (str): The Hugging Face repository ID.
        split_ids (Optional[dict[str, Iterable[int]]]): Optional split IDs for selective loading.
        features (Optional[list[str]]): Optional features for selective loading. The
            nodes and times needed to rebuild samples are kept with them.

    Returns:
        tuple: (allow_patterns, ignore_patterns) for snapshot_download.

    Raises:
        KeyError: If a feature is not in the dataset.
    """
    # include only selected sample ids
    if split_ids is not None:
        allow_patterns = []
        for split, ids in split_ids.items():
            allow_patterns.extend([f"data/{split}/zarr.json"])
            allow_patterns.extend([f"data/{split}/sample_{i:09d}/*" for i in ids])
    else:
        allow_patterns = ["data/*"]

    # ignore unwanted features
    ignore_patterns = []
    if features:
        yaml_path = hf_hub_download(
            repo_id=repo_id,
            filename="variable_schema.yaml",
            repo_type="dataset",
        )
        with open(yaml_path, encoding="utf-8") as f:
            variable_schema = yaml.safe_load(f)

        constant_features = set()
        for split in load_infos_from_hub(repo_id=repo_id).num_samples:
            yaml_path = hf_hub_download(
                repo_id=repo_id,
                filename=f"constants/{split}/constant_schema.yaml",
                repo_type="dataset",
            )
            with open(yaml_path, encoding="utf-8") as f:
                constant_features.update(yaml.safe_load(f))

        # Same selection as when reading. Constants are not stored under data/.
        kept_features = set(
            update_features_for_CGNS_compatibility(
                features, constant_features, variable_schema
            )
        )
        ignore_patterns += [
            f"data/*/{glob.escape(flatten_path(feat))}/*"
            for feat in variable_schema
            if feat not in kept_features
        ]

    return allow_patterns, ignore_patterns


def sample_generator(
    repo_id: str, split: str, ids: Iterable[int], selected_features: list[str]
) -> Iterator[dict[str, Any]]:  # pragma: no cover
    """Generates samples from a Zarr dataset on Hugging Face Hub.

    Args:
        repo_id (str): The Hugging Face repository ID.
        split (str): The dataset split name.
        ids (Iterable[int]): Iterable of sample IDs to generate.
        selected_features (list[str]): List of features to include.

    Yields:
        dict: Dictionary mapping feature names to Zarr arrays.
    """
    # One header build and one HTTP filesystem per set of headers: requests stay
    # lazy and share their connection, and the token follows the Hugging Face rules
    # (HF_TOKEN, cached login, HF_HUB_DISABLE_IMPLICIT_TOKEN).
    headers = build_hf_headers()
    endpoint = os.getenv("HF_ENDPOINT", "").strip().rstrip("/") or None
    for idx in ids:
        sample = {}
        sample_path = f"data/{split}/sample_{idx:09d}"
        for feat in selected_features:
            flatten_feat = flatten_path(feat)
            url = hf_hub_url(
                repo_id=repo_id,
                filename=f"{sample_path}/{flatten_feat}",
                repo_type="dataset",
                revision="main",
                endpoint=endpoint,
            )
            mapper = fsspec.get_mapper(url, headers=headers)
            try:
                store = _RemoteArrayStore.from_mapper(mapper, read_only=True)
                sample[feat] = zarr.open(store, mode="r")
            except zarr.errors.NodeNotFoundError:
                # The sample does not have this feature. Fail if it does not exist.
                sample_url = hf_hub_url(
                    repo_id=repo_id,
                    filename=sample_path,
                    repo_type="dataset",
                    revision="main",
                    endpoint=endpoint,
                )
                zarr.open_group(
                    fsspec.get_mapper(sample_url, headers=headers), mode="r"
                )

        yield sample


def create_zarr_iterable_dataset(
    repo_id: str, split: str, ids: Iterable[int], selected_features: list[str]
) -> IterableDataset:  # pragma: no cover
    """Creates an IterableDataset from Zarr data on Hugging Face Hub.

    Args:
        repo_id (str): The Hugging Face repository ID.
        split (str): The dataset split name.
        ids (Iterable[int]): Iterable of sample IDs.
        selected_features (list[str]): List of features to include.

    Returns:
        IterableDataset: An iterable dataset for streaming access.
    """

    def wrapped_gen():
        yield from sample_generator(repo_id, split, ids, selected_features)

    return IterableDataset.from_generator(
        wrapped_gen,
        split=NamedSplit(split),
        features=None,
    )


# ------------------------------------------------------
# Load from disk
# ------------------------------------------------------

ZarrDatasetDict = dict[str, ZarrDataset]


def init_datasetdict_from_disk(
    path: str | Path,
) -> ZarrDatasetDict:
    """Initializes dataset dictionaries from local Zarr files.

    Args:
        path (Union[str, Path]): Path to the local directory containing the dataset.

    Returns:
        ZarrDatasetDict: Dictionary mapping split names to ZarrDataset objects.
    """
    local_path = Path(path) / "data"
    split_names = [p.name for p in local_path.iterdir() if p.is_dir()]
    schema_path = Path(path) / "variable_schema.yaml"
    features = (
        yaml.safe_load(schema_path.read_text(encoding="utf-8"))
        if schema_path.is_file()
        else {}
    )
    return {
        sn: ZarrDataset(
            zarr.open_group(_LocalStore(local_path / sn), mode="r"),
            path,
            features,
        )
        for sn in split_names
    }


# ------------------------------------------------------
# Load from from hub
# ------------------------------------------------------


def download_datasetdict_from_hub(
    repo_id: str,
    local_dir: str | Path,
    split_ids: dict[str, Iterable[int]] | None = None,
    features: list[str] | None = None,
    overwrite: bool = False,
) -> Path:
    """Downloads dataset from Hugging Face Hub to local directory.

    Args:
        repo_id (str): The Hugging Face repository ID.
        local_dir (Union[str, Path]): Local directory to download to.
        split_ids (Optional[dict[str, Iterable[int]]]): Optional split IDs for selective download.
        features (Optional[list[str]]): Optional features for selective download.
        overwrite (bool): If True, replaces an existing local directory once the download is
            complete: both need disk space meanwhile. A failed download leaves the
            existing one untouched.

    Returns:
        str: Path to the local directory where the dataset has been downloaded.
    """
    allow_patterns, ignore_patterns = _zarr_patterns(repo_id, split_ids, features)

    output_folder = Path(local_dir).expanduser()
    with prepare_folder(output_folder, overwrite) as folder:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            local_dir=folder,
        )
    return output_folder


def init_datasetdict_streaming_from_hub(
    repo_id: str,
    split_ids: dict[str, Iterable[int]] | None = None,
    features: list[str] | None = None,
) -> dict[str, IterableDataset]:  # pragma: no cover
    """Initializes streaming dataset dictionaries from Hugging Face Hub.

    This function creates iterable datasets that stream Zarr data directly from
    the Hugging Face Hub without downloading files locally. It supports selective
    loading of specific splits and features for memory-efficient data access.
    Note that streaming mode is not compatible with private Hugging Face mirrors.

    Args:
        repo_id (str): The Hugging Face repository ID (e.g., "username/dataset_name").
        split_ids (Optional[dict[str, Iterable[int]]]): Optional dictionary mapping split names
            to lists of sample IDs to include. If None, all samples from all splits
            are included.
        features (Optional[list[str]]): Optional list of feature names to include.
            If None, all features from the variable schema are included.

    Returns:
        dict[str, IterableDataset]: Dictionary mapping split names to IterableDataset
            objects for streaming data access.
    """
    hf_endpoint = os.getenv("HF_ENDPOINT", "").strip()
    if hf_endpoint:
        raise RuntimeError("Streaming mode not compatible with private mirror.")

    if features is not None:
        selected_features = features
    else:
        yaml_path = hf_hub_download(
            repo_id=repo_id,
            filename="variable_schema.yaml",
            repo_type="dataset",
        )
        with open(yaml_path, encoding="utf-8") as f:
            variable_schema = yaml.safe_load(f)
        selected_features = list(variable_schema.keys())

    if split_ids is not None:
        selected_ids = split_ids
    else:
        infos = load_infos_from_hub(repo_id=repo_id)
        selected_ids = {
            split: range(n_samples) for split, n_samples in infos.num_samples.items()
        }

    return {
        split: create_zarr_iterable_dataset(repo_id, split, ids, selected_features)
        for split, ids in selected_ids.items()
    }
