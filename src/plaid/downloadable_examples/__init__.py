"""Examples for PLAID objects."""

import multiprocessing as mp
import traceback
from multiprocessing.queues import Queue
from queue import Empty

from plaid.downloadable_examples.config import _HF_REPOS
from plaid.storage import init_streaming_from_hub

from ..containers.sample import Sample

AVAILABLE_EXAMPLES = list(_HF_REPOS.keys())

__all__ = ["samples", "AVAILABLE_EXAMPLES"]

_TIMEOUT = 120  # seconds


def _load_first_sample(repo_id: str, queue: Queue) -> None:
    """Load one sample in a worker to avoid HF streaming shutdown hangs.

    On failure, the traceback is sent instead: some Hub errors cannot be unpickled.
    """
    try:
        datasetdict, converterdict = init_streaming_from_hub(repo_id)
        split = next(iter(converterdict))
        hf_sample = next(iter(datasetdict[split]))
        queue.put(converterdict[split].sample_to_plaid(hf_sample))
    except Exception:  # noqa: BLE001 - reported by the parent process
        queue.put(traceback.format_exc())


def _download_sample(repo_id: str) -> Sample:
    """Download the first example sample and return it as a PLAID sample.

    Raises:
        RuntimeError: If the download fails.
        TimeoutError: If it takes more than ``_TIMEOUT`` seconds.
    """
    queue = mp.Queue(maxsize=1)
    process = mp.Process(target=_load_first_sample, args=(repo_id, queue))
    process.start()

    try:
        for _ in range(_TIMEOUT):
            # Read first: a process that ended has already sent its result, if any.
            alive = process.is_alive()
            try:
                result = queue.get(timeout=1)
            except Empty:
                if alive:
                    continue
                raise RuntimeError(
                    f"The process downloading a sample of '{repo_id}' ended without "
                    f"result (exit code {process.exitcode})"
                ) from None
            if isinstance(result, str):
                raise RuntimeError(
                    f"Could not download a sample of '{repo_id}':\n{result}"
                )
            return result
        raise TimeoutError(f"No sample of '{repo_id}' after {_TIMEOUT} s")
    finally:
        process.terminate()
        process.join()
        queue.close()
        queue.join_thread()


class Samples_example:
    def __init__(self):
        self.cache: dict[str, Sample] = {}

    def __getattr__(self, key):
        if key in _HF_REPOS:
            if key not in self.cache:
                self.cache[key] = _download_sample(_HF_REPOS[key])
            return self.cache[key]
        raise ValueError(f"cant find example sample {key}")


samples = Samples_example()
