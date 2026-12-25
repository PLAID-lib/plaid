"""Callback contracts for the storage API."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..containers.sample import Sample


@dataclass(frozen=True)
class SampleCallbackContext:
    """Sample and metadata provided to a post-write callback.

    ``path`` is the directory where the sample was just written, and files added to it
    are kept with the dataset. When ``save_to_disk`` replaces an existing dataset, this
    directory is temporary and moves to its final place once everything is written: use
    ``path`` during the callback only, and ``split_name`` and ``index`` afterwards.
    """

    sample: Sample
    split_name: str
    index: int
    path: Path


SampleCallback = Callable[[SampleCallbackContext], None]
