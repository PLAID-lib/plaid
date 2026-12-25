"""Reader for hf dataset storage.

- If the environment variable `HF_ENDPOINT` is set, uses a private Hugging Face mirror.

    - Streaming is disabled.
    - The dataset is downloaded locally via `snapshot_download` and loaded from disk.

- If `HF_ENDPOINT` is not set, attempts to load from the public Hugging Face hub.

    - If the dataset is already cached locally, loads from disk.
    - Otherwise, loads from the hub, optionally using streaming mode.
"""

import logging
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import datasets
from datasets import load_dataset, load_from_disk
from huggingface_hub import snapshot_download

from plaid.storage.common.reader import load_infos_from_hub
from plaid.storage.common.writer import prepare_folder

logger = logging.getLogger(__name__)


# ------------------------------------------------------
# Load from disk
# ------------------------------------------------------

HFDatasetDict = Any


def init_datasetdict_from_disk(path: str | Path) -> HFDatasetDict:
    """Initializes a DatasetDict from local disk files.

    Args:
        path (Union[str, Path]): Path to the directory containing the dataset files.

    Returns:
        HFDatasetDict: The loaded dataset dictionary.
    """
    dataset = load_from_disk(dataset_path=str(Path(path) / "data"))
    if not isinstance(dataset, datasets.DatasetDict):  # pragma: no cover
        raise TypeError(
            "Expected DatasetDict when loading hf_datasets backend from disk"
        )
    return dataset


# ------------------------------------------------------
# Load from from hub
# ------------------------------------------------------


def _split_download(
    *,
    repo_id: str,
    tmp_dir: str,
    output_folder: Path,
) -> None:
    infos = load_infos_from_hub(repo_id=repo_id)
    split_names = list(infos.num_samples.keys())
    base = Path(tmp_dir) / "data"
    # Shard names of `push_to_hub`: `{sn}*` would also match the splits starting with `sn`.
    # Old versions of `datasets` add a hash before the extension.
    digits = "[0-9]" * 5
    data_files = {
        sn: str(base / f"{sn}-{digits}-of-{digits}*.parquet") for sn in split_names
    }
    datasetdict = load_dataset(
        "parquet",
        data_files=data_files,
        cache_dir=tmp_dir,
    )
    datasetdict.save_to_disk(Path(output_folder) / "data")


def download_datasetdict_from_hub(
    repo_id: str,
    local_dir: str | Path,
    split_ids: dict[str, Iterable[int]] | None = None,  # noqa: ARG001
    features: list[str] | None = None,  # noqa: ARG001
    overwrite: bool = False,
) -> Path:
    """Downloads a dataset from Hugging Face Hub to local directory.

    Args:
        repo_id (str): The repository ID on Hugging Face Hub.
        local_dir (Union[str, Path]): Local directory to download to.
        split_ids (Optional[dict[str, Iterable[int]]]): Unused parameter for split selection.
        features (Optional[list[str]]): Unused parameter for feature selection.
        overwrite (bool): If True, replaces an existing local directory once the download is
            complete: both need disk space meanwhile. A failed download leaves the
            existing one untouched.

    Returns:
        str: Path to the downloaded dataset.
    """
    output_folder = Path(local_dir).expanduser()

    with (
        prepare_folder(output_folder, overwrite) as folder,
        tempfile.TemporaryDirectory() as tmp_dir,
    ):
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=["data/*"],
            local_dir=tmp_dir,
        )
        _split_download(
            repo_id=repo_id,
            tmp_dir=tmp_dir,
            output_folder=folder,
        )

    return output_folder


def init_datasetdict_streaming_from_hub(
    repo_id: str,
    split_ids: dict[str, Iterable[int]] | None = None,  # noqa: ARG001
    features: list[str] | None = None,
) -> Any:  # pragma: no cover
    """Initializes a streaming DatasetDict from Hugging Face Hub.

    Args:
        repo_id (str): The repository ID on Hugging Face Hub.
        split_ids (Optional[dict[str, Iterable[int]]]): Unused parameter for split selection.
        features (Optional[list[str]]): Optional list of features to load.

    Returns:
        datasets.IterableDatasetDict: The streaming dataset dictionary.
    """
    hf_endpoint = os.getenv("HF_ENDPOINT", "").strip()
    if hf_endpoint:
        raise RuntimeError("Streaming mode not compatible with private mirror.")

    return load_dataset(repo_id, streaming=True, columns=features)
