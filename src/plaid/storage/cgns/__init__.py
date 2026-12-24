"""Package for CGNS storage."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Optional, Union

from datasets import IterableDataset

from ...infos import Infos
from ..callbacks import SampleCallback
from .reader import (
    download_datasetdict_from_hub,
    init_datasetdict_from_disk,
    init_datasetdict_streaming_from_hub,
)
from .writer import (
    configure_dataset_card,
    generate_datasetdict_to_disk,
    push_local_datasetdict_to_hub,
)


class CgnsBackend:
    name = "cgns"

    @staticmethod
    def init_from_disk(path: str | Path) -> dict[str, Any]:
        return init_datasetdict_from_disk(path=path)

    @staticmethod
    def download_from_hub(
        repo_id: str,
        local_dir: str | Path,
        split_ids: dict[str, Iterable[int]] | None = None,
        features: list[str] | None = None,
        overwrite: bool = False,
    ) -> Path:
        return download_datasetdict_from_hub(
            repo_id=repo_id,
            local_dir=local_dir,
            split_ids=split_ids,
            features=features,
            overwrite=overwrite,
        )

    @staticmethod
    def init_datasetdict_streaming_from_hub(
        repo_id: str,
        split_ids: dict[str, Iterable[int]] | None = None,
        features: list[str] | None = None,
    ) -> dict[str, IterableDataset]:
        return init_datasetdict_streaming_from_hub(
            repo_id=repo_id, split_ids=split_ids, features=features
        )

    @staticmethod
    def generate_to_disk(
        output_folder: str | Path,
        generators: dict,
        variable_schema: dict[str, dict] | None = None,
        gen_kwargs: dict[str, dict[str, list]] | None = None,
        num_proc: int = 1,
        verbose: bool = False,
        sample_callback: SampleCallback | None = None,
        worker_initializer: Callable[[], None] | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {
            "output_folder": output_folder,
            "generators": generators,
            "variable_schema": variable_schema,
            "gen_kwargs": gen_kwargs,
            "num_proc": num_proc,
            "verbose": verbose,
            "sample_callback": sample_callback,
        }
        if worker_initializer is not None:  # pragma: no cover
            kwargs["worker_initializer"] = worker_initializer
        return generate_datasetdict_to_disk(**kwargs)

    @staticmethod
    def push_local_to_hub(
        repo_id: str, local_dir: str | Path, num_workers: int = 1
    ) -> None:
        return push_local_datasetdict_to_hub(
            repo_id=repo_id, local_dir=local_dir, num_workers=num_workers
        )

    @staticmethod
    def configure_dataset_card(
        repo_id: str,
        infos: Infos,
        local_dir: str | Path | None = None,
        viewer: bool = False,
        pretty_name: str | None = None,
        dataset_long_description: str | None = None,
        illustration_urls: list[str] | None = None,
        arxiv_paper_urls: list[str] | None = None,
    ) -> None:
        if local_dir is None:
            raise ValueError("local_dir must be provided for cgns backend")
        return configure_dataset_card(
            repo_id=repo_id,
            infos=infos,
            local_dir=local_dir,
            viewer=viewer,
            pretty_name=pretty_name,
            dataset_long_description=dataset_long_description,
            illustration_urls=illustration_urls,
            arxiv_paper_urls=arxiv_paper_urls,
        )

    @staticmethod
    def to_var_sample_dict(
        dataset: object,
        idx: int,
        features: list[str] | None = None,
        indexers: dict[str, Any] | None = None,
    ) -> dict:
        _ = dataset, idx, features, indexers
        raise ValueError("to_dict not available for 'cgns' backend")

    @staticmethod
    def sample_to_var_sample_dict(_sample: Any) -> dict:
        raise ValueError("sample_to_var_sample_dict not available for 'cgns' backend")


__all__ = [
    "configure_dataset_card",
    "download_datasetdict_from_hub",
    "generate_datasetdict_to_disk",
    "init_datasetdict_from_disk",
    "init_datasetdict_streaming_from_hub",
    "push_local_datasetdict_to_hub",
]
