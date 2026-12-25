"""Parallel writes: a dead process or an error stops them, instead of blocking them.

Each write runs in a script with a hard timeout, so that a blocked one fails its test
without blocking the test suite.
"""

import multiprocessing as mp
import os
import signal
import subprocess
import sys
import tempfile
import time

import pytest

from plaid.storage import init_from_disk

TIMEOUT = 90  # seconds, only reached by a blocked write

SCRIPT = """
import multiprocessing as mp
import os, sys, time
from functools import partial
from pathlib import Path

from plaid import Sample
from plaid.storage import save_to_disk
from plaid.storage.common.writer import write_split

tmp = Path(__file__).parent


def build(index):
    sample = Sample()
    sample.add_global("value", float(index))
    return sample


def die(calls, index):
    # Dies at the given call for the last sample.
    if index == 3:
        with open(tmp / "calls", "a") as file:
            file.write("x")
        if (tmp / "calls").stat().st_size == calls:
            (tmp / "death").touch()
            os._exit(9)
    return build(index)


def initialize():
    with open(tmp / f"init-{os.getpid()}", "a") as file:
        file.write("x")


def fail_to_initialize():
    raise OSError("no license")


def block(phase, index):
    # Blocks the first sample of each worker, in the first or second reading.
    with open(tmp / f"read-{index}", "a") as file:
        file.write("x")
    if (tmp / f"read-{index}").stat().st_size == phase:
        (tmp / f"blocked-{index}").touch()
        time.sleep(1000)
    return build(index)


def generate(error, shards_ids):
    for index in (i for shard in shards_ids for i in shard):
        (tmp / f"started-{index}").touch()
        if error is not None:
            if index == 0:
                while not (tmp / "started-1").exists():
                    time.sleep(0.01)
                raise error
            time.sleep(1000)
        yield index


def write(sample, sample_counter):
    (tmp / f"written-{sample_counter}").write_text(str(sample))


def failure(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except BaseException as error:
        return error
    raise AssertionError("no error")


if __name__ == "__main__":
    import multiprocess  # used by ``datasets``

    mp.set_start_method(sys.argv[1])
    multiprocess.set_start_method(sys.argv[1])
"""


def _run(tmp_path, body, method=None):
    """Run ``body`` in the main guard of ``SCRIPT``, and stop its workers if it blocks."""
    script = tmp_path / "write.py"
    script.write_text(SCRIPT + "".join(f"    {line}\n" for line in body.splitlines()))
    # Not in ``tmp_path``: on macOS, its path is too long for the sockets of multiprocessing.
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir,
        open(tmp_path / "log", "w+") as log,
    ):
        process = subprocess.Popen(
            [sys.executable, script, method or mp.get_start_method()],
            stdout=log,
            stderr=log,
            env={**os.environ, "TMPDIR": tmpdir, "HF_HUB_OFFLINE": "1"},
            start_new_session=True,
        )
        try:
            code = process.wait(TIMEOUT)
        except subprocess.TimeoutExpired:
            code = "blocked"
        finally:
            if process.poll() is None:
                if sys.platform == "win32":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        log.seek(0)
        assert code == 0, f"{code}: {log.read()}"


# ``zarr`` and ``hf_datasets`` read all samples once before writing them.
@pytest.mark.parametrize(
    ("backend", "calls", "method"),
    [
        ("cgns", 1, None),
        ("zarr", 1, None),
        ("zarr", 2, None),
        ("hf_datasets", 1, None),
        ("hf_datasets", 2, None),
        ("cgns", 1, "spawn"),
        ("zarr", 1, "spawn"),
    ],
)
def test_dead_worker_stops_the_write(tmp_path, backend, calls, method):
    """A first write is removed, and an existing dataset is kept."""
    _run(
        tmp_path,
        f"""
save = partial(save_to_disk, tmp / "out" / "ds", ids={{"train": [0, 1, 2, 3]}}, backend={backend!r})
def check_death():
    error = failure(save, partial(die, {calls}), num_proc=2, overwrite=True)
    delay = time.time() - (tmp / "death").stat().st_mtime
    print(f"DELAY {{delay:.2f}} {{type(error).__name__}}: {{error}}")
    assert delay < 20
    assert isinstance(error, RuntimeError)
    if ({backend!r}, {calls}) != ("hf_datasets", 2):  # the pool of ``datasets``
        assert "worker process died" in str(error)
        assert "memory" in str(error)
    assert not mp.active_children()
    (tmp / "calls").unlink()
check_death()
assert not (tmp / "out").exists()
save(build)
before = {{p: p.is_file() and p.read_bytes() for p in (tmp / "out").rglob("*")}}
check_death()
assert before == {{p: p.is_file() and p.read_bytes() for p in (tmp / "out").rglob("*")}}
""".strip(),
        method,
    )
    datasets, converters = init_from_disk(tmp_path / "out" / "ds")
    values = [
        float(converters["train"].to_plaid(datasets["train"], i).get_global("value"))
        for i in range(4)
    ]
    assert values == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("method", mp.get_all_start_methods())
def test_order_and_initializer(tmp_path, method):
    """Each sample keeps its index, and each worker is initialized once."""
    _run(
        tmp_path,
        """
batches = [[10], [11, 12], [], [13, 14, 15], [16]]
write_split("train", partial(generate, None), write, batches, 2, worker_initializer=initialize)
""".strip(),
        method,
    )
    written = {p.name: p.read_text() for p in tmp_path.glob("written-*")}
    assert written == {f"written-{i}": str(10 + i) for i in range(7)}
    initialized = [p.read_text() for p in tmp_path.glob("init-*")]
    assert 1 <= len(initialized) <= 2
    assert set(initialized) == {"x"}


@pytest.mark.parametrize("error", ["ValueError('bad')", "KeyboardInterrupt()"])
def test_error_stops_the_other_workers(tmp_path, error):
    """An error keeps its type, without waiting for running nor queued batches."""
    _run(
        tmp_path,
        f"""
expected = {error}
error = failure(write_split, "train", partial(generate, expected), write, [[i] for i in range(20)], 2)
assert (type(error), error.args) == (type(expected), expected.args)
assert not mp.active_children()
""".strip(),
    )
    assert not (tmp_path / "started-19").exists()


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_failing_initializer_stops_the_write(tmp_path, backend):
    _run(
        tmp_path,
        f"""
error = failure(save_to_disk, tmp / "ds", build, {{"train": [0, 1]}}, backend={backend!r}, num_proc=2, worker_initializer=fail_to_initialize)
assert "worker_initializer" in str(error), error
assert not (tmp / "ds").exists()
""".strip(),
    )
    assert "no license" in (tmp_path / "log").read_text()


def _processes_with(text):
    """List the live processes with ``text`` in their environment, except zombies."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/environ", "rb") as file:
                if text.encode() in file.read():
                    found.append(int(pid))
        except OSError:  # ended, or of another user
            continue
    return found


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
@pytest.mark.parametrize("method", ["fork", "forkserver", "spawn"])
@pytest.mark.parametrize(
    ("backend", "phase"),
    # ``cgns`` reads the samples once, the others in the preprocessing then the writing.
    [("cgns", 1), ("zarr", 1), ("zarr", 2), ("hf_datasets", 1), ("hf_datasets", 2)],
)
def test_killed_parent_stops_all_processes(tmp_path, backend, phase, method):
    """No process survives the main one, and the dataset to overwrite is kept."""
    old = tmp_path / "ds" / "old"
    old.parent.mkdir()
    old.write_text("kept")
    script = tmp_path / "write.py"
    script.write_text(
        SCRIPT
        + f"""
    save_to_disk(tmp / "ds", partial(block, {phase}), {{"train": [0, 1, 2]}},
        backend={backend!r}, num_proc=3, overwrite=True)
"""
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        process = subprocess.Popen(
            [sys.executable, script, method],
            env={**os.environ, "TMPDIR": tmpdir, "HF_HUB_OFFLINE": "1"},
            start_new_session=True,
        )
        try:
            deadline = time.time() + TIMEOUT
            while len(list(tmp_path.glob("blocked-*"))) < 3:
                assert process.poll() is None
                assert time.time() < deadline
                time.sleep(0.05)
            assert len(_processes_with(tmpdir)) >= 4
            process.kill()
            process.wait()
            deadline = time.time() + 15
            while (alive := _processes_with(tmpdir)) and time.time() < deadline:
                time.sleep(0.1)
            assert not alive
        finally:
            process.kill()
            process.wait()
            for pid in _processes_with(tmpdir):
                os.kill(pid, signal.SIGKILL)
    assert old.read_text() == "kept"
