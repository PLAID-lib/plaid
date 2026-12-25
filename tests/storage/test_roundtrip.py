"""Write/read roundtrip checks shared by all storage backends."""

import fnmatch
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import call, create_autospec
from urllib.parse import unquote

import CGNS.PAT.cgnsutils as CGU
import fsspec
import numpy as np
import pytest
import zarr
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi

import plaid.storage.cgns.reader as cgns_reader
import plaid.storage.cgns.writer as cgns_writer
import plaid.storage.common.reader as common_reader
import plaid.storage.common.writer as common_writer
import plaid.storage.hf_datasets.reader as hf_datasets_reader
import plaid.storage.reader as storage_reader
import plaid.storage.zarr.reader as zarr_reader
import plaid.storage.zarr.writer as zarr_writer
from plaid.containers.sample import Sample
from plaid.problem_definition import ProblemDefinition
from plaid.storage import init_from_disk, push_to_hub, save_to_disk
from plaid.storage.common.bridge import flat_dict_to_sample_dict, to_sample_dict
from plaid.storage.common.preprocessor import preprocess
from plaid.storage.hf_datasets import HFBackend
from plaid.storage.hf_datasets.writer import _compute_num_shards
from plaid.storage.registry import get_backend
from plaid.storage.writer import _SampleFuncGenerator
from plaid.storage.zarr.bridge import to_var_sample_dict
from plaid.utils.cgns_helper import compare_cgns_trees, flatten_cgns_tree

BACKENDS = ["cgns", "zarr", "hf_datasets"]
FLAT_BACKENDS = ["zarr", "hf_datasets"]
ZONE_SHAPE = np.array([[3, 2, 0], [4, 3, 0]], order="F")


def _make_samples(
    values: list, name: str = "value", times: tuple = (0.0,)
) -> list[Sample]:
    """Build one sample per value, stored as a global scaled by ``1 + time index``."""
    samples = []
    for index, value in enumerate(values):
        sample = Sample()
        for i, time in enumerate(times):
            sample.init_base(2, 2, "Base", time=time)
            sample.init_zone(ZONE_SHAPE, zone="Zone", base="Base", time=time)
            sample.add_global(name, value if i == 0 else (1 + i) * value, time=time)
            # Backends need at least one feature that varies between samples.
            sample.add_global("sample_index", index, time=time)
        samples.append(sample)
    return samples


def _roundtrip(samples: list[Sample], backend: str, path) -> list[Sample]:
    """Write ``samples`` with ``backend`` and read them back."""
    save_to_disk(
        path / "dataset",
        sample_constructor=samples.__getitem__,
        ids={"train": list(range(len(samples)))},
        backend=backend,
    )
    datasets, converters = init_from_disk(path / "dataset")
    return [
        converters["train"].to_plaid(datasets["train"], i) for i in range(len(samples))
    ]


def _assert_same_array(actual, expected) -> None:
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64", "longlong"])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("shape", [(6,), (2, 3)])
def test_roundtrip_numeric(tmp_path, backend, constant, dtype, order, shape):
    base = np.arange(1.0, 7.0).reshape(shape)  # ``np.array`` keeps int64 for longlong
    values = [
        np.array(base * (1 if constant else 1 + i), dtype=dtype, order=order)
        for i in range(2)
    ]

    for sample, value in zip(
        _roundtrip(_make_samples(values), backend, tmp_path), values, strict=True
    ):
        _assert_same_array(sample.get_global("value"), value)
        zone = sample.get_zone("Zone", "Base")
        _assert_same_array(np.asarray(zone[1]), ZONE_SHAPE)


@pytest.mark.parametrize("backend", BACKENDS)
def test_unsupported_dtype_is_refused_with_its_name(tmp_path, backend):
    samples = _make_samples([np.arange(3, dtype=np.ulonglong)] * 2, name="counts")
    with pytest.raises((TypeError, ValueError), match="counts.*uint64"):
        _roundtrip(samples, backend, tmp_path)
    assert not (tmp_path / "dataset").exists()


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("varies", [True, False])
@pytest.mark.parametrize("value", [[1.0, 2.0], 1.0, 1, "text", b"text"])
def test_python_values_are_refused_with_their_node(tmp_path, backend, varies, value):
    samples = [_mesh_sample(0), _mesh_sample(1)]
    for index, sample in enumerate(samples):
        extra = value * (1 + index * varies)
        sample.get_base("Base")[2].append(["Extra", extra, [], "DataArray_t"])

    with pytest.raises(TypeError, match=f"'Base/Extra'.*{type(value).__name__}"):
        _roundtrip(samples, backend, tmp_path)
    assert not (tmp_path / "dataset").exists()


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("texts", [[["a", "b"], ["c", "d"]], [["a"]]])
def test_2d_texts_are_refused_with_their_node(tmp_path, backend, texts):
    samples = [_mesh_sample(0), _mesh_sample(1)]
    for sample, suffix in zip(samples, "xy", strict=True):
        value = np.char.add(np.array(texts), suffix)
        sample.get_base("Base")[2].append(["Extra", value, [], "DataArray_t"])

    with pytest.raises(ValueError, match="'Base/Extra'.*2D"):
        _roundtrip(samples, backend, tmp_path)


def test_hf_datasets_selections_read_their_own_rows(tmp_path):
    _roundtrip(_make_samples([10.0, 11.0, 12.0, 13.0]), "hf_datasets", tmp_path)
    datasets, converters = init_from_disk(tmp_path / "dataset")
    dataset, converter = datasets["train"], converters["train"]

    def read(selection):
        return [
            float(converter.to_plaid(selection, i).get_global("value"))
            for i in range(len(selection))
        ]

    selection = dataset.select([3, 0, 0])
    assert read(selection) == [13.0, 10.0, 10.0]
    assert converter.to_plaid(selection, -3).get_global("value") == 13.0
    for index in (3, -4):
        with pytest.raises(IndexError):
            converter.to_plaid(selection, index)
    for index in (4, -5):
        with pytest.raises(IndexError):
            converter.to_plaid(dataset, index)

    assert read(dataset.select(range(1, 3))) == [11.0, 12.0]
    assert read(selection.select([1, 0])) == [10.0, 13.0]
    assert read(dataset.filter(lambda row: row["Global/value"][0] % 2)) == [11.0, 13.0]
    shuffled = dataset.shuffle(seed=0)
    order = [row["Global/value"][0] for row in shuffled]
    assert order != [10.0, 11.0, 12.0, 13.0]
    assert read(shuffled) == order
    parts = dataset.train_test_split(test_size=2, seed=1)
    for part in parts.values():
        assert read(part) == [row["Global/value"][0] for row in part]
    assert sorted(read(parts["train"]) + read(parts["test"])) == [10, 11, 12, 13]


@pytest.mark.parametrize("backend", BACKENDS)
def test_roundtrip_same_bytes_different_shapes(tmp_path, backend):
    values = [np.zeros((2, 3)), np.zeros((3, 2))]

    for sample, value in zip(
        _roundtrip(_make_samples(values), backend, tmp_path), values, strict=True
    ):
        _assert_same_array(sample.get_global("value"), value)


@pytest.mark.parametrize("backend", BACKENDS)
def test_roundtrip_name_starting_with_time(tmp_path, backend):
    values = [np.arange(3.0), np.arange(3.0) + 1]
    samples = _make_samples(values, name="TimeStep")

    for sample, value in zip(
        _roundtrip(samples, backend, tmp_path), values, strict=True
    ):
        _assert_same_array(sample.get_global("TimeStep"), value)


@pytest.mark.parametrize("backend", BACKENDS)
def test_roundtrip_3d(tmp_path, backend):
    values = [k * np.arange(1.0, 25.0).reshape(2, 3, 4) for k in (1, 3)]
    samples = _make_samples(values, times=(0.0, 1.0))

    for sample, value in zip(
        _roundtrip(samples, backend, tmp_path), values, strict=True
    ):
        _assert_same_array(sample.get_global("value", time=0.0), value)
        _assert_same_array(sample.get_global("value", time=1.0), 2 * value)


@pytest.mark.parametrize("backend", BACKENDS)
def test_roundtrip_string_per_sample(tmp_path, backend):
    values = ["ab00", "ab01"]

    for sample, value in zip(
        _roundtrip(_make_samples(values), backend, tmp_path), values, strict=True
    ):
        node_value = sample.get_feature_by_path("Global/value")
        _assert_same_array(node_value, np.frombuffer(value.encode(), dtype="S1"))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("shape", [(6,), (2, 3), (2, 3, 4), (2, 3, 2, 2)])
def test_roundtrip_several_times(tmp_path, backend, constant, shape):
    base = np.arange(1, 1 + np.prod(shape), dtype="float32").reshape(shape)
    values = [base, base if constant else 5 * base]
    samples = _make_samples(values, times=(0.0, 1.0, 2.0))

    for sample, value in zip(
        _roundtrip(samples, backend, tmp_path), values, strict=True
    ):
        for i in range(3):
            _assert_same_array(
                sample.get_global("value", time=float(i)), (1 + i) * value
            )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
def test_roundtrip_string_several_times(tmp_path, backend, constant):
    samples, expected = [], []
    for i in range(2):
        texts = ["ab00", "c", "ab00", "defgh" if constant else f"defgh{i}"]
        sample = Sample()
        for time, text in enumerate(texts):
            sample.add_global("value", text, time=float(time))
            sample.add_global("sample_index", i, time=float(time))
        samples.append(sample)
        expected.append(texts)

    for sample, texts in zip(
        _roundtrip(samples, backend, tmp_path), expected, strict=True
    ):
        for time, text in enumerate(texts):
            _assert_same_array(
                sample.get_feature_by_path("Global/value", time=float(time)),
                np.frombuffer(text.encode(), dtype="S1"),
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_roundtrip_same_bytes_at_different_times(tmp_path, backend):
    samples = _make_samples([np.zeros((2, 3)), np.ones((2, 3))], times=(0.0, 1.0))
    for sample in samples:
        sample.add_global("zeros", np.zeros((2, 3)), time=0.0)
        sample.add_global("zeros", np.zeros((2, 6)), time=1.0)

    for sample in _roundtrip(samples, backend, tmp_path):
        _assert_same_array(sample.get_global("zeros", time=0.0), np.zeros((2, 3)))
        _assert_same_array(sample.get_global("zeros", time=1.0), np.zeros((2, 6)))


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize(
    "other", [np.zeros((3, 2)), np.zeros((2, 3), dtype="int64"), np.zeros(6)]
)
def test_write_rejects_layout_change_between_times(tmp_path, backend, other):
    samples = _make_samples([np.arange(3.0), np.arange(3.0) + 1], times=(0.0, 1.0))
    for sample in samples:
        sample.add_global("zeros", np.zeros((2, 3)), time=0.0)
        sample.add_global("zeros", other, time=1.0)

    with pytest.raises(ValueError, match="Global/zeros.*between times"):
        _roundtrip(samples, backend, tmp_path)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("name", ["TimeConstant", "a__b", "__a"])
def test_roundtrip_special_names(tmp_path, backend, constant, name):
    values = [np.arange(3.0), np.arange(3.0) + (not constant)]
    samples = _make_samples(values, name=name, times=(0.0, 1.0))

    for sample, value in zip(
        _roundtrip(samples, backend, tmp_path), values, strict=True
    ):
        _assert_same_array(sample.get_global(name, time=0.0), value)
        _assert_same_array(sample.get_global(name, time=1.0), 2 * value)
        _assert_same_array(
            sample.get_feature_by_path("Base/Time/TimeValues", time=1.0),
            np.array([1.0]),
        )


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_write_rejects_reserved_suffix(tmp_path, backend):
    samples = _make_samples([np.arange(3.0), np.arange(3.0) + 1], name="my_times")

    with pytest.raises(ValueError, match="reserved.*Global/my_times"):
        _roundtrip(samples, backend, tmp_path)


def test_zarr_write_rejects_ambiguous_names(tmp_path):
    schema = {"Base/a__b": {}, "Base/a/b": {}}

    with pytest.raises(ValueError, match="share the same zarr key"):
        zarr_writer.generate_datasetdict_to_disk(tmp_path, {}, schema)


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_roundtrip_raw_sample(tmp_path, backend):
    """Samples read without the converter keep their names and strings."""
    samples = _make_samples(["ab00", "ab01"], name="a__b")
    _roundtrip(samples, backend, tmp_path)
    datasets, converters = init_from_disk(tmp_path / "dataset")

    sample = converters["train"].sample_to_plaid(datasets["train"][1])

    _assert_same_array(
        sample.get_feature_by_path("Global/a__b"), np.frombuffer(b"ab01", dtype="S1")
    )


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("times", [(0.0,), (0.0, 1.0)])
@pytest.mark.parametrize("shape", [(4,), (2, 4), (2, 3, 4)])
@pytest.mark.parametrize("indexer", [[-1, 0], slice(1, 3)])
def test_indexers_apply_at_each_time(tmp_path, backend, times, shape, indexer):
    base = np.arange(1.0, 1 + np.prod(shape)).reshape(shape)
    values = [base, 5 * base]
    _roundtrip(_make_samples(values, times=times), backend, tmp_path)
    datasets, converters = init_from_disk(tmp_path / "dataset")

    for i, value in enumerate(values):
        sample = converters["train"].to_plaid(
            datasets["train"],
            i,
            features=["Global/value"],
            indexers={"Global/value": indexer},
        )
        for k, time in enumerate(times):
            _assert_same_array(
                sample.get_global("value", time=time), (1 + k) * value[..., indexer]
            )


@pytest.mark.parametrize("times", [(0.0,), (0.0, 1.0)])
@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_indexers_reject_invalid_indices(tmp_path, backend, times):
    samples = _make_samples([np.arange(4.0), np.arange(4.0) + 1], times=times)
    _roundtrip(samples, backend, tmp_path)
    datasets, converters = init_from_disk(tmp_path / "dataset")

    for indexer, error in [
        ([4], IndexError),
        ([-5], IndexError),
        ([[0, 1]], ValueError),
    ]:
        # NumPy checks the features that hold several times.
        message = "'Global/value'" if len(times) == 1 else None
        with pytest.raises(error, match=message):
            converters["train"].to_dict(
                datasets["train"], 0, indexers={"Global/value": indexer}
            )


@pytest.mark.parametrize("times", [(0.0,), (0.0, 1.0)])
@pytest.mark.parametrize("shape", [(4,), (2, 4)])
@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_indexers_accept_only_integers(tmp_path, backend, shape, times):
    base = np.arange(1.0, 1 + np.prod(shape)).reshape(shape)
    _roundtrip(_make_samples([base, 5 * base], times=times), backend, tmp_path)
    datasets, converters = init_from_disk(tmp_path / "dataset")

    def read(indexer):
        return converters["train"].to_plaid(
            datasets["train"], 0, indexers={"Global/value": indexer}
        )

    for indexer, expected in [
        ([], []),
        (np.array([]), []),
        ((3, -1), [3, -1]),
        (range(2), [0, 1]),
        (np.array([-1, 0], dtype=np.int8), [-1, 0]),
        (np.array([3, 0], dtype=np.uint64), [3, 0]),
        ([np.uint64(3), np.int64(-1)], [3, -1]),
        ([np.array(3), 0], [3, 0]),
        (np.array([3, 0], dtype=object), [3, 0]),
    ]:
        sample = read(indexer)
        for k, time in enumerate(times):
            np.testing.assert_array_equal(
                sample.get_global("value", time=time),
                (1 + k) * base[..., np.array(expected, dtype=np.int64)],
            )

    for indexer in [
        [True, False, False, True],
        np.array([True, False, False, True]),
        [True, 2],
        [np.True_, 2],
        [1.7],
        [1.0],
        np.array([1.0], dtype=np.float32),
        np.array([1, 1.5], dtype=object),
        np.array([True, 2], dtype=object),
        ["1"],
    ]:
        with pytest.raises(TypeError, match="'Global/value' must contain integers"):
            read(indexer)

    for indexer in [np.array([2**64 - 1], dtype=np.uint64), [np.uint64(2**64 - 1)]]:
        with pytest.raises(IndexError, match="out-of-bounds"):
            read(indexer)


def test_read_rejects_old_interleaved_layout():
    """Older versions joined 3D arrays along axis 1 but stored last-axis intervals."""
    flat = {
        "Global/value": np.zeros((2, 6, 4)),
        "Global/value_times": np.array([0.0, 0, 4, 1.0, 4, 8]),
    }
    with pytest.raises(ValueError, match="regenerate"):
        flat_dict_to_sample_dict(flat, {})


@pytest.mark.parametrize("memory_safe", [False, True])
def test_zarr_to_cgns(tmp_path, memory_safe):
    values = [np.arange(6.0).reshape(2, 3), np.ones((2, 3))]
    sample, _ = _roundtrip(_make_samples(values), "zarr", tmp_path)

    sample.save_to_dir(tmp_path / "sample", memory_safe=memory_safe)
    loaded = Sample.load_from_dir(tmp_path / "sample")

    _assert_same_array(loaded.get_zone("Zone", "Base")[1], ZONE_SHAPE)
    _assert_same_array(loaded.get_global("value"), values[0])
    assert compare_cgns_trees(loaded.get_tree(), sample.get_tree())


_CONCURRENT_IO = """
import multiprocessing as mp
import sys
import threading
from pathlib import Path

import numpy as np

from plaid.containers.sample import Sample

root = Path(sys.argv[1])
sample = Sample()
for i in range(20):
    sample.add_global(f"value_{i}", np.full((20, 30), float(i)))
sample.save_to_dir(root / "sample")
errors = []


def check(directory):
    loaded = Sample.load_from_dir(directory)
    for i in range(20):
        value = loaded.get_global(f"value_{i}")
        assert value.shape == (20, 30) and (value == i).all()


def work(k):
    try:
        for i in range(20):
            check(root / "sample")
            sample.save_to_dir(root / f"sample_{k}_{i}")
            check(root / f"sample_{k}_{i}")
    except BaseException as error:
        errors.append(error)


threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(4)]
for thread in threads:
    thread.start()
if "fork" in mp.get_all_start_methods():
    # Forking while other threads do I/O must not leave the lock held in the child.
    for _ in range(10):
        process = mp.get_context("fork").Process(target=check, args=(root / "sample",))
        process.start()
        process.join(20)
        assert process.exitcode == 0, process.exitcode
for thread in threads:
    thread.join()
assert not errors, errors
"""


def test_concurrent_cgns_io(tmp_path):
    # Unprotected concurrent pyCGNS calls crash the interpreter: use a subprocess.
    # On Windows, pyCGNS 6.3.5 also crashes at times without concurrency, likely because
    # CGNS.MAP.save reads its context after freeing it.
    # Only a crash at every attempt is a failure.
    access_violation = 0xC0000005
    for attempt in range(3):
        root = tmp_path / str(attempt)
        root.mkdir()
        result = subprocess.run(
            [sys.executable, "-c", _CONCURRENT_IO, str(root)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != access_violation:
            break
    assert result.returncode == 0, result.stderr


class _Lookup:
    """Picklable ``sample_constructor`` over a list of samples."""

    def __init__(self, samples):
        self.samples = samples

    def __call__(self, index):
        return self.samples[index]


def _mesh_sample(index, times=(0.0,), *, fields=(), zone_nodes=3):
    """Build a sample with one zone and the given vertex fields at each time."""
    sample = Sample()
    for time in times:
        sample.init_base(2, 2, "Base", time=time)
        sample.init_zone(np.array([[zone_nodes, 1, 0]]), zone="Zone", time=time)
        for name in fields:
            value = np.arange(zone_nodes, dtype="float32") + index + time
            sample.add_field(name, value, time=time)
        sample.add_global("index", index, time=time)
    return sample


def _several_bases(times_of_second_base):
    sample = _mesh_sample(0, (0.0, 1.0), fields=["p"])
    for time in times_of_second_base:
        sample.init_base(2, 2, "Other", time=time)
        sample.init_zone(ZONE_SHAPE, zone="Zone", base="Other", time=time)
    return sample


def _node_without_value(index, value, time=1.0):
    """Add a node that can be missing, without value, or with a value."""
    sample = _mesh_sample(index, (0.0, 1.0))
    if not isinstance(value, str):
        zone = sample.get_zone("Zone", "Base", time=time)
        zone[2].append(["Extra", value, [], "UserDefinedData_t"])
    return sample


HETEROGENEOUS = {
    "field": lambda: [
        _mesh_sample(0, fields=["p", "u"]),
        _mesh_sample(1, fields=["p"]),
        _mesh_sample(2, fields=[]),
    ],
    "field_several_times": lambda: [
        _mesh_sample(0, (0.0, 1.0), fields=["p", "u"]),
        _mesh_sample(1, (0.0, 2.0, 3.0), fields=["p"]),
        _mesh_sample(2, (0.5,), fields=[], zone_nodes=4),
    ],
    "base_at_one_time": lambda: [_several_bases([1.0]), _several_bases([1.0])],
    "base_at_varying_times": lambda: [
        _several_bases([1.0]),
        _several_bases([0.0, 1.0]),
        _several_bases([]),
    ],
    "node_at_varying_times": lambda: [
        _node_without_value(0, None),
        _node_without_value(1, "missing"),
        _node_without_value(2, np.arange(3.0)),
        _node_without_value(3, None, time=0.0),
    ],
}


def _assert_same_samples(actual, expected):
    assert len(actual) == len(expected)
    for sample, reference in zip(actual, expected, strict=True):
        assert sorted(sample.data) == sorted(reference.data)
        for time, tree in reference.data.items():
            assert compare_cgns_trees(sample.data[time], tree)


def _save_and_load(path, splits, backend, num_proc=1, **kwargs):
    samples = [sample for values in splits.values() for sample in values]
    ids, start = {}, 0
    for split, values in splits.items():
        ids[split] = list(range(start, start + len(values)))
        start += len(values)
    save_to_disk(path, _Lookup(samples), ids, backend=backend, num_proc=num_proc)
    datasets, converters = init_from_disk(path)
    return {
        split: [
            converters[split].to_plaid(datasets[split], i, **kwargs)
            for i in range(len(datasets[split]))
        ]
        for split in splits
    }


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("case", HETEROGENEOUS)
def test_roundtrip_heterogeneous(tmp_path, backend, num_proc, case):
    samples = HETEROGENEOUS[case]()

    loaded = _save_and_load(tmp_path / "ds", {"train": samples}, backend, num_proc)

    _assert_same_samples(loaded["train"], samples)
    if backend != "cgns":
        datasets, converters = init_from_disk(tmp_path / "ds")
        raw = [converters["train"].sample_to_plaid(s) for s in datasets["train"]]
        _assert_same_samples(raw, samples)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("case", HETEROGENEOUS)
def test_roundtrip_heterogeneous_splits(tmp_path, backend, single, case):
    """All features are constant in each split, or in splits of several samples."""
    samples = HETEROGENEOUS[case]()
    splits = {
        f"split_{i}": [sample] * (1 if single and i == 0 else 2)
        for i, sample in enumerate(samples)
    }

    loaded = _save_and_load(tmp_path / "ds", splits, backend)

    for split, expected in splits.items():
        _assert_same_samples(loaded[split], expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_roundtrip_node_without_value_in_one_split(tmp_path, backend):
    """The node varies in a split, and exists without any value in the other."""
    splits = {
        "train": [_node_without_value(i, np.arange(3.0) + i) for i in range(2)],
        "test": [_node_without_value(i, None) for i in range(2)],
    }

    loaded = _save_and_load(tmp_path / "ds", splits, backend)

    for split, expected in splits.items():
        _assert_same_samples(loaded[split], expected)


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_heterogeneous_feature_selection(tmp_path, backend):
    samples = HETEROGENEOUS["field_several_times"]()

    loaded = _save_and_load(
        tmp_path / "ds",
        {"train": samples},
        backend,
        features=["Base/Zone/VertexFields/u"],
    )["train"]

    _assert_same_array(
        loaded[0].get_field("u", time=1.0), np.arange(3.0, dtype="f4") + 1
    )
    for sample in loaded:
        assert "p" not in sample.get_field_names()
    assert loaded[1].get_field_names() == []


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("num_proc", [1, 2])
def test_roundtrip_only_constants(tmp_path, backend, num_proc):
    samples = [_mesh_sample(0, (0.0, 1.0), fields=["p"])] * 3

    loaded = _save_and_load(
        tmp_path / "ds", {"train": samples, "test": samples[:2]}, backend, num_proc
    )

    _assert_same_samples(loaded["train"], samples)
    _assert_same_samples(loaded["test"], samples[:2])


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("times", [(0.0,), (0.0, 1.0)])
@pytest.mark.parametrize(
    "empty", [np.zeros(0, "float32"), np.zeros((2, 0), "int32"), ""]
)
def test_roundtrip_empty_arrays(tmp_path, backend, num_proc, constant, times, empty):
    full = (
        "ab"
        if isinstance(empty, str)
        else np.ones(empty.shape[:-1] + (3,), empty.dtype)
    )
    samples = _make_samples([0, 0], name="unused", times=times)
    for i, sample in enumerate(samples):
        for k, time in enumerate(times):
            is_empty = k == 0 and (constant or i == 0)
            sample.add_global("value", empty if is_empty else full, time=time)

    loaded = _save_and_load(tmp_path / "ds", {"train": samples}, backend, num_proc)

    _assert_same_samples(loaded["train"], samples)


def test_roundtrip_empty_leading_dimension(tmp_path):
    samples = _make_samples([np.zeros((0, 3)), np.ones((2, 3))])
    loaded = _save_and_load(tmp_path / "zarr", {"train": samples}, "zarr")
    _assert_same_samples(loaded["train"], samples)

    with pytest.raises(Exception) as error:
        _save_and_load(tmp_path / "hf", {"train": samples}, "hf_datasets")
    assert "only supports empty arrays along the last" in str(error.value.__cause__)


@pytest.mark.parametrize("num_proc", [1, 2])
def test_empty_split_cgns(tmp_path, num_proc):
    splits = {"train": [_mesh_sample(0), _mesh_sample(1)], "test": []}

    loaded = _save_and_load(tmp_path / "ds", splits, "cgns", num_proc)

    _assert_same_samples(loaded["train"], splits["train"])
    assert loaded["test"] == []


def _typed_sample(index: int, types: dict[float, str | None]) -> Sample:
    """Build a sample whose node ``Foo`` has the given CGNS type at each time."""
    sample = Sample()
    for time, cgns_type in types.items():
        sample.init_base(2, 2, "Base", time=time)
        zone = sample.init_zone(ZONE_SHAPE, zone="Zone", base="Base", time=time)
        sample.add_global("sample_index", index, time=time)
        if cgns_type is not None:
            field = ["v", np.arange(3.0) + index, [], "DataArray_t"]
            zone[2].append(["Foo", None, [field], cgns_type])
    return sample


_SOLUTION, _DISCRETE = {0.0: "FlowSolution_t"}, {0.0: "DiscreteData_t"}


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize(
    "splits",
    [
        {"train": [_SOLUTION, _DISCRETE]},
        {"train": [_SOLUTION, _DISCRETE, _SOLUTION, _DISCRETE]},  # within a shard
        {"train": [_SOLUTION, _SOLUTION], "test": [_DISCRETE, _DISCRETE]},
        {"train": [{0.0: "FlowSolution_t", 1.0: "DiscreteData_t"}] * 2},
    ],
    ids=["samples", "shard", "splits", "times"],
)
def test_write_rejects_cgns_type_change(tmp_path, backend, num_proc, splits):
    samples = {
        name: [_typed_sample(i, types) for i, types in enumerate(split)]
        for name, split in splits.items()
    }

    with pytest.raises(
        ValueError, match="'Base/Zone/Foo'.*'FlowSolution_t'.*'DiscreteData_t'"
    ):
        _save_and_load(tmp_path / "ds", samples, backend, num_proc)
    assert not (tmp_path / "ds").exists()


@pytest.mark.parametrize("backend", BACKENDS)
def test_roundtrip_cgns_types(tmp_path, backend):
    """A missing node is not a type change, and ``cgns`` stores each sample whole."""
    other = _DISCRETE if backend == "cgns" else _SOLUTION
    samples = [_typed_sample(i, t) for i, t in enumerate([_SOLUTION, {0.0: None}])]
    splits = {"train": samples, "test": [_typed_sample(2, other)]}

    loaded = _save_and_load(tmp_path / "ds", splits, backend)

    for name, expected in splits.items():
        _assert_same_samples(loaded[name], expected)


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("num_proc", [1, 2])
def test_empty_split_rejected(tmp_path, backend, num_proc):
    splits = {"train": [_mesh_sample(0), _mesh_sample(1)], "test": []}

    with pytest.raises(ValueError, match="split 'test' is empty"):
        _save_and_load(tmp_path / "ds", splits, backend, num_proc)
    assert not (tmp_path / "ds").exists()


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
def test_raw_sample_keeps_dtype(tmp_path, backend, dtype):
    values = [np.arange(6, dtype=dtype).reshape(2, 3) + i for i in range(2)]
    samples = _make_samples(values, times=(0.0, 1.0))
    _save_and_load(tmp_path / "ds", {"train": samples}, backend)
    datasets, converters = init_from_disk(tmp_path / "ds")

    raw = [converters["train"].sample_to_plaid(s) for s in datasets["train"]]

    _assert_same_samples(raw, samples)


def _snapshot(path):
    return {
        p.relative_to(path): p.read_bytes() if p.is_file() else None
        for p in path.rglob("*")
    }


def _fail_on_second(index):
    if index == 1:
        raise RuntimeError("cannot build sample")
    return _mesh_sample(index)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("failure", ["sample", "pb_defs"])
def test_failed_overwrite_keeps_dataset(tmp_path, backend, num_proc, failure):
    path = tmp_path / "ds"
    _save_and_load(path, {"train": [_mesh_sample(0), _mesh_sample(1)]}, backend)
    before = _snapshot(tmp_path)

    with pytest.raises(Exception):  # noqa: B017 (depends on the backend)
        save_to_disk(
            path,
            _fail_on_second if failure == "sample" else _mesh_sample,
            {"train": [0, 1]},
            backend=backend,
            num_proc=num_proc,
            overwrite=True,
            pb_defs={"pb": "invalid"} if failure == "pb_defs" else None,
        )

    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("link", [True, False])
def test_overwrite_replaces_dataset(tmp_path, backend, link):
    path = real = tmp_path / "ds"
    if link:
        real = tmp_path / "elsewhere" / "real"
        real.mkdir(parents=True)
        path.symlink_to(real)
    _save_and_load(path, {"old": [_mesh_sample(0)] * 3}, backend)
    datasets, converters = init_from_disk(path)

    def overwrite():
        # The dataset being replaced can be the source of the new one.
        save_to_disk(
            path,
            lambda i: converters["old"].to_plaid(datasets["old"], i),
            {"new": [0, 1]},
            backend=backend,
            overwrite=True,
            pb_defs={
                "pb": ProblemDefinition(
                    input_features=["Global/index"],
                    output_features=["Base/Zone/VertexFields/p"],
                    train_split={"new": [0]},
                    test_split={"new": [1]},
                )
            },
        )

    if sys.platform == "win32" and backend != "cgns":
        # Windows cannot rename the open files of a loaded dataset.
        with pytest.raises(PermissionError):
            overwrite()
        assert list(init_from_disk(path)[0]) == ["old"]
        (kept,) = real.parent.glob("*-new")
        assert list(init_from_disk(kept)[0]) == ["new"]
        return
    overwrite()

    assert path.is_symlink() == link
    assert [p.name for p in real.parent.iterdir()] == [real.name]
    datasets, converters = init_from_disk(path)
    assert list(datasets) == ["new"]
    _assert_same_samples(
        [converters["new"].to_plaid(datasets["new"], i) for i in range(2)],
        [_mesh_sample(0)] * 2,
    )


def test_overwrite_rejects_file(tmp_path):
    (tmp_path / "file").write_text("content")
    (tmp_path / "link").symlink_to(tmp_path / "absent")

    for name in ["file", "link"]:
        with pytest.raises(FileExistsError, match="not a directory"):
            save_to_disk(tmp_path / name, _mesh_sample, {"train": [0]}, overwrite=True)

    assert (tmp_path / "file").read_text() == "content"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file", "link"]


@pytest.mark.parametrize("n_failures", [1, 2])
def test_failed_swap_keeps_old_dataset(tmp_path, monkeypatch, caplog, n_failures):
    """The second failure prevents putting the old dataset back in place."""
    path = tmp_path / "ds"
    _save_and_load(path, {"old": [_mesh_sample(0)]}, "cgns")
    before = _snapshot(path)
    rename = Path.rename
    failures = []

    def failing_rename(self, target):
        if Path(target) == path and len(failures) < n_failures:
            failures.append(self)
            raise OSError("cannot rename")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(OSError, match="cannot rename"):
        save_to_disk(path, _mesh_sample, {"new": [1]}, backend="cgns", overwrite=True)

    (new,) = tmp_path.glob("*-new")
    assert list(init_from_disk(new)[0]) == ["new"]
    assert str(new) in caplog.text
    (kept,) = set(tmp_path.iterdir()) - {new}
    assert _snapshot(kept) == before
    if n_failures == 1:
        assert kept == path
    else:
        assert str(kept) in caplog.text


def test_overwrite_survives_failed_cleanup(tmp_path, monkeypatch, caplog):
    path = tmp_path / "ds"
    _save_and_load(path, {"old": [_mesh_sample(0)]}, "cgns")
    rmtree = shutil.rmtree

    def failing_rmtree(target, *args, **kwargs):
        if str(target).endswith("-old"):
            raise OSError("busy")
        return rmtree(target, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", failing_rmtree)
    save_to_disk(path, _mesh_sample, {"new": [1]}, backend="cgns", overwrite=True)

    assert list(init_from_disk(path)[0]) == ["new"]
    assert "Cannot remove the old dataset" in caplog.text


def test_sample_callback_when_overwriting(tmp_path):
    path = tmp_path / "ds"
    _save_and_load(path, {"train": [_mesh_sample(0)]}, "cgns")

    def callback(context):
        assert Sample.load_from_dir(context.path).get_global("index") == 5
        (context.path / "marker").write_text("done")

    save_to_disk(
        path,
        _mesh_sample,
        {"train": [5]},
        backend="cgns",
        overwrite=True,
        sample_callback=callback,
    )

    marker = path / "data" / "train" / "sample_000000000" / "marker"
    assert marker.read_text() == "done"


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """Serve the dataset saved in ``tmp_path / "hub"`` as a Hub repository."""
    hub = tmp_path / "hub"

    def hf_hub_download(repo_id, filename, repo_type):  # noqa: ARG001
        assert (hub / filename).is_file(), f"404: {filename}"
        return str(hub / filename)

    def snapshot_download(
        repo_id,  # noqa: ARG001
        repo_type,  # noqa: ARG001
        local_dir,
        allow_patterns,
        ignore_patterns=(),
    ):
        # Same rules as ``huggingface_hub.utils.filter_repo_objects``.
        def matches(name, patterns):
            return any(
                fnmatch.fnmatch(name, p + "*" if p.endswith("/") else p)
                for p in patterns
            )

        for file in hub.rglob("*"):
            name = file.relative_to(hub).as_posix()
            if (
                file.is_file()
                and matches(name, allow_patterns)
                and not matches(name, ignore_patterns)
            ):
                target = Path(local_dir) / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(file, target)
        return str(local_dir)

    for module in (common_reader, zarr_reader):
        monkeypatch.setattr(module, "hf_hub_download", hf_hub_download)
    for module in (common_reader, zarr_reader, cgns_reader, hf_datasets_reader):
        monkeypatch.setattr(module, "snapshot_download", snapshot_download)
    get_mapper = fsspec.get_mapper
    monkeypatch.setattr(
        zarr_reader.fsspec,
        "get_mapper",
        lambda url, **_: get_mapper(str(hub / unquote(url.split("/resolve/main/")[1]))),
    )
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    return hub


def _hub_samples():
    # The zone, its fields and their times all vary between samples.
    return [
        _mesh_sample(0, (0.0, 1.0), fields=["p", "p[0]", "u"]),
        _mesh_sample(1, (0.0, 2.0), fields=["p", "p[0]"], zone_nodes=4),
        _mesh_sample(2, (0.0,), fields=["u"], zone_nodes=5),
    ]


@pytest.mark.parametrize("name", ["p", "p[0]"])
def test_zarr_partial_download(tmp_path, fake_hub, name):
    samples = _hub_samples()
    _save_and_load(fake_hub, {"train": samples, "test": samples[:2]}, "zarr")
    feature = f"Base/Zone/VertexFields/{name}"

    storage_reader.download_from_hub(
        "org/ds", tmp_path / "local", split_ids={"train": [0, 2]}, features=[feature]
    )

    datasets, converters = init_from_disk(tmp_path / "local")
    assert list(datasets) == ["train"]
    assert datasets["train"].ids == [0, 2]
    stored = {key for sample in datasets["train"] for key in sample}
    assert {feature, f"{feature}_times", "Base/Zone", "Base/Zone_times"} <= stored
    assert not {k for k in stored if k.startswith("Global/index")}
    assert {k for k in stored if "VertexFields/" in k and "GridLocation" not in k} == {
        feature,
        f"{feature}_times",
    }
    full_datasets, full_converters = init_from_disk(fake_hub)
    for i in (0, 2):
        _assert_same_samples(
            [converters["train"].to_plaid(datasets["train"], i, features=[feature])],
            [
                full_converters["train"].to_plaid(
                    full_datasets["train"], i, features=[feature]
                )
            ],
        )


def test_zarr_partial_download_rejects_unknown_feature(tmp_path, fake_hub):
    _save_and_load(fake_hub, {"train": _hub_samples()}, "zarr")

    with pytest.raises(KeyError, match="Global/typo"):
        storage_reader.download_from_hub(
            "org/ds", tmp_path / "local", features=["Global/typo"]
        )


def test_zarr_partial_download_read_without_selection(tmp_path, fake_hub):
    _save_and_load(fake_hub, {"train": _make_samples([1.0, 2.0])}, "zarr")
    storage_reader.download_from_hub(
        "org/ds", tmp_path / "local", features=["Global/value"]
    )
    datasets, converters = init_from_disk(tmp_path / "local")

    with pytest.raises(ValueError, match="Global/sample_index.*`features`"):
        converters["train"].to_plaid(datasets["train"], 0)


def test_zarr_streaming_heterogeneous(fake_hub):
    samples = _hub_samples()
    _save_and_load(fake_hub, {"train": samples}, "zarr")

    datasets, converters = storage_reader.init_streaming_from_hub("org/ds")
    streamed = [converters["train"].sample_to_plaid(s) for s in datasets["train"]]
    _assert_same_samples(streamed, samples)

    missing = zarr_reader.sample_generator("org/ds", "train", [9], ["Global/index"])
    with pytest.raises(FileNotFoundError):
        next(missing)


def _dataset_with_chunks(path):
    """Two samples with an array of 2 chunks, a text and ``a__b``."""
    samples = [Sample(), Sample()]
    for index, sample in enumerate(samples):
        sample.add_global("large", np.arange(5_000_010.0) + index)
        sample.add_global("text", f"text {index}")
        sample.add_global("a__b", 1.0 + index)
    _save_and_load(path, {"train": samples}, "zarr")
    return init_from_disk(path)


def test_zarr_missing_chunk_is_refused(tmp_path):
    datasets, converters = _dataset_with_chunks(tmp_path / "ds")
    dataset, converter = datasets["train"], converters["train"]
    folder = tmp_path / "ds/data/train/sample_000000001"
    (folder / "Global__large/c/1").unlink()

    message = r"'Global/large'.*sample_000000001.Global__large.c.1"
    with pytest.raises(FileNotFoundError, match=message):
        converter.to_plaid(dataset, 1)
    with pytest.raises(FileNotFoundError, match=message):
        converter.to_plaid(dataset, 1, features=["Global/large"])
    with pytest.raises(FileNotFoundError, match=message):
        converter.sample_to_plaid(dataset[1])
    with pytest.raises(FileNotFoundError, match=message):
        dataset[1]["Global/large"][:]

    # What does not need the lost chunk is still read, also in a worker process.
    for loaded in (dataset, pickle.loads(pickle.dumps(dataset))):
        converter.to_plaid(loaded, 0)
        sample = converter.to_plaid(loaded, 1, features=["Global/text"])
        assert sample.get_global("text").tobytes() == b"text 1"
        for indexer in (slice(3, 5), [3, 4]):
            sample = converter.to_plaid(
                loaded,
                1,
                features=["Global/large"],
                indexers={"Global/large": indexer},
            )
            assert sample.get_global("large").tolist() == [4.0, 5.0]
        for indexer in (slice(5_000_000, 5_000_002), [5_000_001]):
            with pytest.raises(FileNotFoundError, match=message):
                converter.to_plaid(
                    loaded,
                    1,
                    features=["Global/large"],
                    indexers={"Global/large": indexer},
                )


@pytest.mark.parametrize("name", ["text", "a__b"])
def test_zarr_missing_chunk_names_the_feature(tmp_path, name):
    datasets, converters = _dataset_with_chunks(tmp_path / "ds")
    folder = tmp_path / "ds/data/train/sample_000000000"
    shutil.rmtree(folder / f"Global__{name}" / "c")

    with pytest.raises(FileNotFoundError, match=f"'Global/{name}'.*sample_000000000"):
        converters["train"].to_plaid(datasets["train"], 0)


def test_zarr_missing_chunk_of_old_dataset_is_zero(tmp_path):
    """Before the ``plaid_all_chunks`` attribute, zero chunks were not written."""
    datasets, converters = _dataset_with_chunks(tmp_path / "ds")
    array = tmp_path / "ds/data/train/sample_000000001/Global__large"
    metadata = json.loads((array / "zarr.json").read_text())
    del metadata["attributes"]["plaid_all_chunks"]
    (array / "zarr.json").write_text(json.dumps(metadata))
    (array / "c/1").unlink()

    sample = converters["train"].to_plaid(datasets["train"], 1)
    assert sample.get_global("large")[4_999_999:].tolist() == [5_000_000.0] + [0.0] * 10


def test_zarr_missing_chunk_after_reading_many_old_arrays(tmp_path):
    datasets, converters = _dataset_with_chunks(tmp_path / "ds")
    dataset, converter = datasets["train"], converters["train"]
    old = tmp_path / "ds/data/train/sample_000000000/Global__large"
    metadata = json.loads((old / "zarr.json").read_text())
    del metadata["attributes"]["plaid_all_chunks"]
    (old / "zarr.json").write_text(json.dumps(metadata))
    (old / "c/1").unlink()
    (tmp_path / "ds/data/train/sample_000000001/Global__large/c/1").unlink()

    unmarked = dataset.zarr_group.store._unmarked
    unmarked.update(f"array_{index}" for index in range(10_001))
    assert converter.to_plaid(dataset, 0).get_global("large")[-1] == 0.0
    assert len(unmarked) < 10
    with pytest.raises(FileNotFoundError, match="'Global/large'.*sample_000000001"):
        converter.to_plaid(dataset, 1)


@pytest.mark.skipif(
    not hasattr(zarr.core.codec_pipeline, "FusedCodecPipeline"),
    reason="this version of zarr has no synchronous reads",
)
def test_zarr_missing_chunk_with_synchronous_reads(tmp_path):
    path = "zarr.core.codec_pipeline.FusedCodecPipeline"
    with zarr.config.set({"codec_pipeline.path": path}):
        datasets, converters = _dataset_with_chunks(tmp_path / "ds")
        dataset, converter = datasets["train"], converters["train"]
        (tmp_path / "ds/data/train/sample_000000001/Global__large/c/1").unlink()

        assert converter.to_plaid(dataset, 0).get_global("large")[-1] == 5_000_009.0
        with pytest.raises(FileNotFoundError, match="'Global/large'.*sample_000000001"):
            converter.to_plaid(dataset, 1)


def test_zarr_streaming_missing_chunk(fake_hub):
    _save_and_load(fake_hub, {"train": _make_samples([1.0, 2.0])}, "zarr")
    (fake_hub / "data/train/sample_000000001/Global__value/c/0").unlink()

    datasets, converters = storage_reader.init_streaming_from_hub("org/ds")
    stream = iter(datasets["train"])
    converters["train"].sample_to_plaid(next(stream))
    sample = next(stream)
    with pytest.raises(FileNotFoundError, match="'Global/value'.*sample_000000001"):
        converters["train"].sample_to_plaid(sample)


def _flat(sample):
    return flatten_cgns_tree(sample.get_tree(0.0))[0] if sample.data else {}


@pytest.fixture
def stream_parquet(fake_hub, monkeypatch):
    """Let ``load_dataset`` stream the parquet file written by ``_fill_hub``."""

    def fake_load_dataset(repo_id, *, streaming, columns):  # noqa: ARG001
        files = {"new": str(fake_hub / "data" / "new-00000-of-00001.parquet")}
        return load_dataset(
            "parquet", data_files=files, streaming=streaming, columns=columns
        )

    monkeypatch.setattr(hf_datasets_reader, "load_dataset", fake_load_dataset)


@pytest.mark.usefixtures("stream_parquet")
@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize(
    "features",
    [
        ["Base/Zone/VertexFields/p"],
        ["Global/index"],
        ["Global/index", "Base/Zone/VertexFields/u"],
        ["Global/constant"],  # no column to stream
        [],
        None,
    ],
)
def test_partial_streaming(fake_hub, backend, features):
    samples = [
        _mesh_sample(0, (0.0, 1.0), fields=["p", "u"]),
        _mesh_sample(1, (0.0, 2.0), fields=["p", "u"], zone_nodes=4),
        _mesh_sample(2, (0.0,), fields=["u"], zone_nodes=5),
    ]
    for sample in samples:
        sample.add_global("constant", 7.0, time=0.0)
    _fill_hub(fake_hub, samples, backend)

    streams, converters = storage_reader.init_streaming_from_hub(
        "org/ds", features=features
    )
    streamed = [converters["new"].sample_to_plaid(row) for row in streams["new"]]

    datasets, converters = init_from_disk(fake_hub)
    _assert_same_samples(
        streamed,
        [converters["new"].to_plaid(datasets["new"], i, features) for i in range(3)],
    )
    for name in ("p", "u"):
        kept = features is None or f"Base/Zone/VertexFields/{name}" in features
        assert (f"Base/Zone/VertexFields/{name}" in _flat(streamed[0])) == kept
    assert ("Global/constant" in _flat(streamed[0])) == (
        features is None or "Global/constant" in features
    )


@pytest.mark.usefixtures("stream_parquet")
@pytest.mark.parametrize("backend", FLAT_BACKENDS)
def test_partial_streaming_refuses_unknown_or_lost_features(fake_hub, backend):
    _fill_hub(fake_hub, [_mesh_sample(i, fields=["p"]) for i in range(2)], backend)
    with pytest.raises(KeyError, match="Global/typo"):
        storage_reader.init_streaming_from_hub("org/ds", features=["Global/typo"])

    feature = "Base/Zone/VertexFields/p"
    streams, converters = storage_reader.init_streaming_from_hub(
        "org/ds", features=[feature]
    )
    row = dict(next(iter(streams["new"])))
    del row[feature]
    with pytest.raises(ValueError, match=f"'{feature}' are missing"):
        converters["new"].sample_to_plaid(row)


GEOMETRY = {"Base", "Base/Zone", "Base/Zone/ZoneType", "Base/Zone/GridCoordinates"} | {
    f"Base/Zone/GridCoordinates/Coordinate{axis}" for axis in "XY"
}


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("name", ["Sol", "VertexFields"])
@pytest.mark.parametrize(
    "requested, expected",
    [
        (["p"], GEOMETRY | {"{}", "{}/GridLocation", "{}/p"}),
        (["GridLocation"], GEOMETRY | {"{}", "{}/GridLocation"}),
        (["", "p"], GEOMETRY | {"{}", "{}/GridLocation", "{}/p"}),
        ([""], {"Base", "Base/Zone", "{}"}),
    ],
)
def test_partial_read_of_any_solution_name(
    tmp_path, backend, name, requested, expected
):
    samples = [_mesh_sample(i, fields=["p", "u"]) for i in range(2)]
    for sample in samples:
        sample.set_nodes(np.arange(6.0).reshape(3, 2))
        CGU.getNodeByPath(sample.get_tree(), "Base/Zone/VertexFields")[0] = name
    solution = f"Base/Zone/{name}"
    features = [f"{solution}/{feature}".rstrip("/") for feature in requested]

    (sample, _) = _save_and_load(
        tmp_path / "ds", {"train": samples}, backend, features=features
    )["train"]

    paths = {
        path
        for path in _flat(sample)
        if path != "CGNSLibraryVersion" and "/Time" not in path
    }
    assert paths == {path.format(solution) for path in expected}


def _fill_hub(hub, samples, backend):
    pb_defs = {
        "pb": ProblemDefinition(
            input_features=["Global/index"],
            output_features=["Base/Zone/VertexFields/p"],
            train_split={"new": [0]},
            test_split={"new": [1]},
        )
    }
    ids = {"new": range(len(samples))}
    save_to_disk(hub, samples.__getitem__, ids, backend=backend, pb_defs=pb_defs)
    if backend == "hf_datasets":  # the Hub holds parquet files
        dataset = load_from_disk(str(hub / "data"))["new"]
        dataset.to_parquet(hub / "data" / "new-00000-of-00001.parquet")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("exists", [True, False])
def test_download_with_overwrite(tmp_path, fake_hub, backend, exists):
    samples = [_mesh_sample(0), _mesh_sample(1)]
    _fill_hub(fake_hub, samples, backend)
    path = tmp_path / "work" / "ds"
    if exists:  # not loaded: Windows could not replace it
        save_to_disk(path, _mesh_sample, {"old": [2, 3]}, backend=backend)

    storage_reader.download_from_hub("org/ds", path, overwrite=True)

    assert [p.name for p in path.parent.iterdir()] == ["ds"]
    assert (path / "problem_definitions" / "pb.yaml").is_file()
    datasets, converters = init_from_disk(path)
    assert list(datasets) == ["new"]
    _assert_same_samples(
        [converters["new"].to_plaid(datasets["new"], i) for i in range(2)], samples
    )

    before = _snapshot(path)
    with pytest.raises(ValueError, match="Set `overwrite`"):
        storage_reader.download_from_hub("org/ds", path)
    assert _snapshot(path) == before


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("failure", ["data", "infos"])
def test_interrupted_download_keeps_dataset(
    tmp_path, fake_hub, monkeypatch, backend, failure
):
    _fill_hub(fake_hub, [_mesh_sample(0), _mesh_sample(1)], backend)
    path = tmp_path / "work" / "ds"
    _save_and_load(path, {"old": [_mesh_sample(2), _mesh_sample(3)]}, backend)
    before = _snapshot(path.parent)

    def interrupted(*_, local_dir=None, **__):
        if local_dir is not None:
            (Path(local_dir) / "data").mkdir(parents=True)
        raise KeyboardInterrupt

    if failure == "data":
        module = {
            "cgns": cgns_reader,
            "zarr": zarr_reader,
            "hf_datasets": hf_datasets_reader,
        }[backend]
        monkeypatch.setattr(module, "snapshot_download", interrupted)
        with pytest.raises(KeyboardInterrupt):
            get_backend(backend).download_from_hub("org/ds", path, overwrite=True)
        assert _snapshot(path.parent) == before
    else:
        monkeypatch.setattr(storage_reader, "save_infos_to_disk", interrupted)

    with pytest.raises(KeyboardInterrupt):
        storage_reader.download_from_hub("org/ds", path, overwrite=True)
    assert _snapshot(path.parent) == before


@pytest.mark.parametrize("backend", ["cgns", "zarr"])
def test_push_to_hub_uses_existing_hub_methods(tmp_path, monkeypatch, backend):
    path = tmp_path / "ds"
    _save_and_load(path, {"train": [_mesh_sample(0), _mesh_sample(1)]}, backend)
    # Unknown methods and arguments raise, as with the installed huggingface_hub.
    api = create_autospec(HfApi, instance=True)
    api.list_repo_files.return_value = []
    monkeypatch.setattr(common_writer, "HfApi", lambda: api)
    card = create_autospec(common_writer.DatasetCard)
    monkeypatch.setattr(common_writer, "DatasetCard", card)

    push_to_hub("org/ds", path, num_workers=2)

    api.list_repo_files.assert_called_once_with("org/ds", repo_type="dataset")
    uploads = [c for c in api.mock_calls if c[0].startswith(("create", "upload"))]
    # ``upload_folder`` requires an existing repository.
    assert uploads[0] == call.create_repo("org/ds", repo_type="dataset", exist_ok=True)
    assert uploads[1] == call.upload_folder(
        folder_path=path,
        repo_id="org/ds",
        repo_type="dataset",
        allow_patterns=["data/*"],
        ignore_patterns=["*.tmp"],
    )
    card.return_value.push_to_hub.assert_called_once_with("org/ds")


def _record_call(directory, value):
    # One file per call: on Windows, processes appending to one file lose lines.
    with tempfile.NamedTemporaryFile(prefix=f"{value}_", dir=directory, delete=False):
        pass


def _recorded_calls(directory):
    return sorted(path.name.split("_")[0] for path in directory.iterdir())


class _CountedConstructor:
    """Picklable constructor recording its calls in a directory."""

    def __init__(self, path):
        self.path = path

    def __call__(self, index):
        _record_call(self.path, index)
        return _mesh_sample(index)


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize(
    "backend, n_passes", [("cgns", 1), *zip(FLAT_BACKENDS, "22", strict=True)]
)
def test_number_of_constructor_calls(tmp_path, backend, n_passes, num_proc):
    calls = tmp_path / "calls"
    calls.mkdir()
    save_to_disk(
        tmp_path / "dataset",
        _CountedConstructor(calls),
        {"train": [0, 1, 2, 3, 4], "test": [5]},
        backend=backend,
        num_proc=num_proc,
    )

    assert _recorded_calls(calls) == sorted("012345" * int(n_passes))


class _Initializer:
    """Picklable worker initializer recording the process id in a directory."""

    def __init__(self, path):
        self.path = path

    def __call__(self):
        _record_call(self.path, os.getpid())


def test_hf_datasets_generation_calls_worker_initializer(tmp_path):
    pids = tmp_path / "pids"
    pids.mkdir()
    generators = {"train": _SampleFuncGenerator(_mesh_sample)}
    gen_kwargs = {"train": {"shards_ids": [[0, 1], [2, 3]]}}
    _, schema, *_ = preprocess(generators, gen_kwargs, verbose=False)

    def generate(num_proc):
        HFBackend.generate_to_disk(
            tmp_path / f"dataset_{num_proc}",
            generators,
            schema,
            gen_kwargs=gen_kwargs,
            num_proc=num_proc,
            worker_initializer=_Initializer(pids),
        )

    generate(1)
    assert not _recorded_calls(pids)

    generate(2)
    called = _recorded_calls(pids)
    assert called
    assert len(called) == len(set(called))
    assert str(os.getpid()) not in called


@pytest.mark.parametrize("module", [cgns_writer, zarr_writer])
def test_parallel_generation_requires_shards(tmp_path, module):
    with pytest.raises(ValueError, match="shards_ids"):
        module.generate_datasetdict_to_disk(
            tmp_path, {"train": lambda: iter(())}, {}, num_proc=2
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize(
    "split",
    ["", ".", "..", "../../out", "tr/x", "tr\\x", "tr x", "tr-x", "train\n", "all"],
)
def test_invalid_split_name_writes_nothing(tmp_path, backend, overwrite, split):
    called = []
    ids = {"train": [0], split: [1]}
    path = tmp_path / "parent" / "ds"
    if overwrite:
        path.mkdir(parents=True)
        (path / "old").touch()
    before = sorted(tmp_path.rglob("*"))

    with pytest.raises(ValueError, match="Invalid split name"):
        save_to_disk(path, called.append, ids, backend=backend, overwrite=overwrite)

    assert not called
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("split", ["\u00e9t\u00e9", "train_1", "a.b", "0"])
def test_valid_split_name(tmp_path, backend, split):
    samples = _make_samples([1.0, 2.0])
    save_to_disk(tmp_path / "ds", samples.__getitem__, {split: [0, 1]}, backend=backend)
    datasets, converters = init_from_disk(tmp_path / "ds")
    assert list(datasets) == [split]
    assert converters[split].to_plaid(datasets[split], 1).get_global("value") == 2.0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("path", ["Global/value", "Base/Zone", "Base"])
@pytest.mark.parametrize("name", ["", ".", "..", " a", "a\\b", "a\tb", "a\nb"])
def test_name_lost_by_a_backend_is_not_written(tmp_path, backend, path, name):
    """Trees given to ``Sample(data=...)`` are only checked when written."""
    samples = _make_samples([1.0, 2.0])
    for sample in samples:
        CGU.getNodeByPath(sample.get_tree(), path)[0] = name
    samples = [Sample(data=sample.data) for sample in samples]

    with pytest.raises(ValueError, match="cannot be empty"):
        _roundtrip(samples, backend, tmp_path)
    assert not (tmp_path / "dataset").exists()


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("name", ["n\u00e9", "x" * 33])
def test_names_only_refused_by_cgns_are_kept(tmp_path, backend, name):
    samples = _make_samples([1.0, 2.0])
    for sample in samples:
        CGU.getNodeByPath(sample.get_tree(), "Global/value")[0] = name
    loaded = _roundtrip(samples, backend, tmp_path)
    values = [flatten_cgns_tree(s.get_tree())[0][f"Global/{name}"] for s in loaded]
    assert values == [1.0, 2.0]


def test_read_zarr_dataset_with_a_name_now_refused(tmp_path, monkeypatch):
    samples = _make_samples([1.0, 2.0])
    for sample in samples:
        CGU.getNodeByPath(sample.get_tree(), "Global/value")[0] = " a"
    with monkeypatch.context() as patch:  # as written by an older version
        patch.setattr("plaid.storage.common.preprocessor._check_lost_name", lambda _: 0)
        loaded = _roundtrip(samples, "zarr", tmp_path)
    assert [sample.get_global(" a") for sample in loaded] == [1.0, 2.0]

    datasets, converters = init_from_disk(tmp_path / "dataset")
    sample = converters["train"].to_plaid(datasets["train"], 0)
    assert sample.get_global(" a") == 1.0
    assert " a" in str(list(converters["train"].plaid_to_dict(sample)))


def test_invalid_arguments(tmp_path):
    with pytest.raises(ValueError, match="backend 'unknown'"):
        save_to_disk(tmp_path / "x", _mesh_sample, {"train": [0]}, backend="unknown")
    with pytest.raises(ValueError, match="flat_cst"):
        to_sample_dict({}, {"train": {}}, {})
    with pytest.raises(ValueError, match="flat_dict.*Global/v"):
        flat_dict_to_sample_dict({"Global/v": np.zeros(1)}, {})
    with pytest.raises(ValueError, match="flat_cst.*Global/v"):
        common_writer.save_constants_to_disk(
            tmp_path,
            {"train": {"Global/v": {"dtype": "float64", "ndim": 2}}},
            {"train": {"Global/v": np.zeros(1)}},
        )
    with pytest.raises(ValueError, match="split 'train'"):
        _compute_num_shards({"train": []})


def test_values_after_the_last_time_interval_are_refused():
    times = np.array([0.0, 0, 2, 1.0, 2, 3])
    flat = {"Global/v": np.arange(4.0), "Global/v_times": times}
    with pytest.raises(ValueError, match="intervals of 'Global/v' do not match"):
        flat_dict_to_sample_dict(flat, {})


@pytest.mark.parametrize("dtype", ["float32", ">f4"])
def test_constants_are_written_with_the_dtype_of_the_schema(tmp_path, dtype):
    common_writer.save_constants_to_disk(
        tmp_path,
        {"train": {"Global/v": {"dtype": dtype, "ndim": 1}}},
        {"train": {"Global/v": np.array([1.0, 2.0], dtype=">f8")}},
    )
    folder = tmp_path / "constants" / "train"
    assert (folder / "data.mmap").read_bytes() == b"\0\0\x80\x3f\0\0\0\x40"
    layout = json.loads((folder / "layout.json").read_text())
    assert layout == {"Global/v": {"offset": 0, "shape": [2], "dtype": "<f4"}}


def test_save_constants_accepts_a_str_path(tmp_path):
    common_writer.save_constants_to_disk(str(tmp_path), {"train": {}}, {"train": {}})
    assert (tmp_path / "constants" / "train" / "layout.json").is_file()


def test_zarr_dataset_ids(tmp_path):
    group = zarr.open_group(tmp_path / "split", mode="w")
    for index in (10, 2):
        group.create_group(f"sample_{index:09d}")
    (tmp_path / "split" / "sample_notes.txt").touch()

    assert zarr_reader.ZarrDataset(group, tmp_path).ids == [2, 10]
    # Other stores have no directory to list
    group = zarr.open_group(zarr.storage.MemoryStore(), mode="w")
    group.create_group("sample_000000003")
    assert zarr_reader.ZarrDataset(group, tmp_path).ids == [3]


def test_preprocess_keeps_constants_after_empty_shard():
    generators = {"train": _SampleFuncGenerator(_mesh_sample)}
    expected = preprocess(generators, {"train": {"shards_ids": [[0, 1]]}})
    actual = preprocess(generators, {"train": {"shards_ids": [[], [0, 1]]}})

    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("local", [True, False])
def test_zarr_reads_only_the_requested_features(tmp_path, monkeypatch, local):
    """Other arrays are not opened from a local store: it is slow with many fields."""
    root = zarr.open_group(tmp_path / "train" if local else zarr.storage.MemoryStore())
    sample = root.create_group("sample_000000000")
    for name in ("a", "b", "c"):
        sample.create_array(name, data=np.full(2, ord(name)))
    dataset = zarr_reader.ZarrDataset(root, tmp_path)
    if local:
        monkeypatch.delattr(zarr.Group, "array_keys")

    read = to_var_sample_dict(dataset, 0, ["b", "missing"])
    assert list(read) == ["b"]
    np.testing.assert_array_equal(read["b"], [98, 98])
    assert set(to_var_sample_dict(dataset, 0, None)) == {"a", "b", "c"}


@pytest.mark.parametrize("backend", BACKENDS)
def test_splits_have_the_order_of_infos(tmp_path, backend):
    """Not the order of the disk, which changes the result of ``plaid-tools``."""
    names = ["z", "b", "x", "a", "test", "c", "train"]
    samples = _make_samples([np.arange(3.0)] * len(names))
    ids = {name: [i] for i, name in enumerate(names)}
    save_to_disk(tmp_path / "ds", samples.__getitem__, ids, backend=backend)
    datasets, converters = init_from_disk(tmp_path / "ds")
    expected = ["train", "test", "a", "b", "c", "x", "z"]
    assert list(datasets) == list(converters) == expected
