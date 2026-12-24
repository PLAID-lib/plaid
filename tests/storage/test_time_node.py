"""``<Base>/Time`` is only stored by the cgns backend: the others refuse to lose it."""

import CGNS.PAT.cgnslib as CGL
import CGNS.PAT.cgnsutils as CGU
import numpy as np
import pytest

from plaid.containers.sample import Sample
from plaid.storage import init_from_disk, save_to_disk

BACKENDS = ["cgns", "zarr", "hf_datasets"]
FLAT_BACKENDS = ["zarr", "hf_datasets"]


def _sample(index=0, times=(0.0,)):
    sample = Sample()
    for time in times:
        sample.init_base(2, 2, "Base", time=time)
        sample.add_global("index", float(index), time=time)
    return sample


def _node(sample, path, time=0.0):
    return CGU.getNodeByPath(sample.data[time], path)


def _save(path, samples, backend, **kwargs):
    ids = {"train": list(range(len(samples)))}
    save_to_disk(path, samples.__getitem__, ids, backend=backend, **kwargs)


def _load(path):
    datasets, converters = init_from_disk(path)
    dataset = datasets["train"]
    return [converters["train"].to_plaid(dataset, i) for i in range(len(dataset))]


def _set_time_value(sample):
    _node(sample, "Global/Time")[1] = np.array([10.0])


def _add_physical_time_step(sample):
    CGL.newDataArray(_node(sample, "Base/Time"), "PhysicalTimeStep", np.array([0.1]))


def _set_iteration(sample):
    _node(sample, "Base/Time/IterationValues")[1] = np.array([57], dtype=np.int32)


def _set_other_time(sample):
    _node(sample, "Base/Time/TimeValues")[1] = np.array([3.0])


# What to change in a sample, and the path of the changed node
CHANGES = {
    "value": (_set_time_value, "Global/Time"),
    "physical_time_step": (_add_physical_time_step, "Base/Time/PhysicalTimeStep"),
    "iteration": (_set_iteration, "Base/Time/IterationValues"),
}


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize(
    ("change", "path"),
    [*CHANGES.values(), (_set_other_time, "Base/Time/TimeValues")],
    ids=[*CHANGES, "other_time"],
)
def test_write_refuses_a_time_node_that_would_be_lost(tmp_path, backend, change, path):
    samples = [_sample(0), _sample(1)]
    change(samples[1])
    with pytest.raises(ValueError, match=f"'{path}' .*'cgns' backend"):
        _save(tmp_path / "ds", samples, backend)
    assert not (tmp_path / "ds").exists()


@pytest.mark.parametrize(("change", "path"), CHANGES.values(), ids=CHANGES)
def test_cgns_keeps_the_time_node(tmp_path, change, path):
    samples = [_sample(0), _sample(1)]
    change(samples[1])
    _save(tmp_path / "ds", samples, "cgns")
    actual = _node(_load(tmp_path / "ds")[1], path)[1]
    np.testing.assert_array_equal(actual, _node(samples[1], path)[1])


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_refused_time_node_keeps_the_overwritten_dataset(tmp_path, backend):
    _save(tmp_path / "ds", [_sample(1), _sample(2)], backend)
    files = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    samples = [_sample(3), _sample(4)]
    _set_iteration(samples[1])
    with pytest.raises(ValueError, match="IterationValues"):
        _save(tmp_path / "ds", samples, backend, overwrite=True)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == files


@pytest.mark.parametrize("target", BACKENDS)
@pytest.mark.parametrize("source", BACKENDS)
@pytest.mark.parametrize("times", [(0.0,), (0.1, 1.0, 1e6 + 0.1)])
def test_ordinary_times_can_be_written_again(tmp_path, source, target, times):
    _save(tmp_path / "a", [_sample(0, times), _sample(1, times)], source)
    _save(tmp_path / "b", _load(tmp_path / "a"), target)
    for index, sample in enumerate(_load(tmp_path / "b")):
        assert sample.get_all_time_values() == list(times)
        for time in times:
            assert sample.get_global("index", time=time) == index
            assert _node(sample, "Base/Time/TimeValues", time)[1] == [time]
            assert _node(sample, "Base/Time/IterationValues", time)[1] == [1]


def _single_precision(sample):
    _node(sample, "Base/Time/TimeValues", 0.1)[1] = np.array([0.1], dtype=np.float32)


def _int64_2d(sample):
    _node(sample, "Base/Time/IterationValues", 0.1)[1] = np.array([[1]])
    _node(sample, "Base/Time", 0.1)[1] = np.array(1)


def _no_values(sample):
    for path in ("Base/Time", "Base/Time/IterationValues", "Base/Time/TimeValues"):
        _node(sample, path, 0.1)[1] = None


def _no_nodes(sample):
    CGU.removeChildByName(_node(sample, "Base", 0.1), "Time")


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize(
    "change", [_single_precision, _int64_2d, _no_values, _no_nodes]
)
def test_same_time_written_in_another_way_is_accepted(tmp_path, backend, change):
    samples = [_sample(0, (0.1,)), _sample(1, (0.1,))]
    for sample in samples:
        change(sample)
    _save(tmp_path / "ds", samples, backend)
    for sample in _load(tmp_path / "ds"):
        assert _node(sample, "Base/Time/TimeValues", 0.1)[1] == [0.1]


def _untyped_nodes(sample):
    """Read again a sample written without ``Time`` by an older version."""
    for path in ("Base/Time", "Base/Time/IterationValues", "Base/Time/TimeValues"):
        _node(sample, path, 0.1)[3] = "None"


@pytest.mark.parametrize("change", [_no_nodes, _untyped_nodes])
@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_ordinary_sample_with_missing_or_untyped_time(tmp_path, backend, first, change):
    """The nodes are set when reading, with their CGNS types."""
    samples = [_sample(0, (0.1,)), _sample(1, (0.1,))]
    change(samples[first])
    _save(tmp_path / "ds", samples, backend)
    for sample in _load(tmp_path / "ds"):
        assert _node(sample, "Base/Time", 0.1)[3] == "BaseIterativeData_t"
        assert _node(sample, "Base/Time/TimeValues", 0.1)[3] == "DataArray_t"


def test_add_global_refuses_time():
    sample = _sample()
    with pytest.raises(ValueError, match="cannot be named 'Time'"):
        sample.add_global("Time", 10.0)
    assert _node(sample, "Global/Time")[1] == [1]
