"""The storage format has a version only if plaid 1.1.0 would misread the dataset."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from huggingface_hub import HfApi

import plaid.storage.reader as storage_reader
import plaid.storage.writer as storage_writer
from plaid.cli.plaidcheck import check_dataset
from plaid.cli.serve import ServeContext
from plaid.cli.tools import merge, partition, subset
from plaid.containers.sample import Sample
from plaid.infos import FORMAT_VERSION, Infos
from plaid.storage import init_from_disk, push_to_hub, save_to_disk
from plaid.storage.common.reader import load_infos_from_disk
from plaid.storage.common.writer import save_infos_to_disk

FLAT = {"zarr", "hf_datasets"}
BACKENDS = ["cgns", "zarr", "hf_datasets"]


def _chars(text: str) -> np.ndarray:
    return np.frombuffer(text.encode(), dtype="S1")


def _array(*shape: int, start: float = 0.0) -> np.ndarray:
    return np.arange(start, start + np.prod(shape), dtype=float).reshape(shape)


class _Constructor:
    """Picklable constructor of samples given as ``{time: {name: value}}``."""

    def __init__(self, samples):
        self.samples = samples

    def __call__(self, index):
        sample = Sample()
        for time, values in self.samples[index].items():
            sample.init_base(2, 2, "Base", time=time)
            sample.add_global("index", float(index), time=time)
            global_node = next(n for n in sample.data[time][2] if n[0] == "Global")
            for name, value in values.items():
                node_type = "UserDefinedData_t" if name == "Node" else "DataArray_t"
                global_node[2].append([name, value, [], node_type])
        return sample


def _save(path, samples, backend, **kwargs):
    ids = {"train": list(range(len(samples)))}
    save_to_disk(path, _Constructor(samples), ids, backend=backend, **kwargs)


def _version(path) -> int | None:
    return yaml.safe_load((path / "infos.yaml").read_text()).get("format_version")


def _one(*values, name="x"):
    """Samples with one time, without the node for a value that is a string."""
    return [{0.0: {} if isinstance(v, str) else {name: v}} for v in values]


def _two(*pairs):
    """Samples with two times."""
    return [{0.0: {"x": first}, 1.0: {"x": second}} for first, second in pairs]


MISSING = "missing"
PLAIN = _one(_array(3), _array(3, start=1))
NEW = _one(_chars("été"), _chars("abcde"))

# Samples, and the backends in which plaid 1.1.0 misreads what is written. All cases were
# checked against its real code. See ``uses_new_format`` for one exception, which is
# "empty_array" with hf_datasets.
CASES = {
    "plain": (PLAIN, set()),
    "single_sample": (_one(_array(3)), set()),
    "2d_varying_with_time": (
        _two((_array(2, 3), _array(2, 4)), (_array(2, 1),) * 2),
        set(),
    ),
    "3d": (_one(_array(2, 2, 2), _array(2, 2, 2, start=1)), {"hf_datasets"}),
    "3d_single_sample": (_one(_array(2, 3, 4)), {"hf_datasets"}),
    "3d_same_at_each_time": (
        _two((_array(2, 3, 4),) * 2, (_array(2, 3, 4, start=1),) * 2),
        {"hf_datasets"},
    ),
    "3d_constant": (_one(_array(2, 3, 4)) * 2, set()),
    "3d_varying_with_time": (
        _two((_array(2, 3, 4), _array(2, 3, 4, start=1)), (_array(2, 3, 4),) * 2),
        FLAT,
    ),
    "3d_varying_with_time_constant": (
        _two((_array(2, 3, 4), _array(2, 3, 4, start=1))) * 2,
        FLAT,
    ),
    "text": (_one(_chars("abc"), _chars("de")), {"zarr"}),
    "text_constant": (_one(_chars("abc")) * 2, set()),
    "text_accented": (NEW, FLAT),
    "text_accented_constant": (_one(_chars("été")) * 2, FLAT),
    "text_varying_with_time": (
        _two((_chars("abc"), _chars("de")), (_chars("a"), _chars("b"))),
        {"zarr"},
    ),
    "text_varying_with_time_constant": (_two((_chars("abc"), _chars("de"))) * 2, FLAT),
    "empty_text": (_one(_chars(""), _chars("a")), {"zarr"}),
    "empty_text_constant": (_one(_chars("")) * 2, set()),
    "empty_array": (_one(_array(0), _array(3)), {"zarr"}),
    "empty_2d_array": (_one(_array(2, 0), _array(2, 3)), set()),
    "no_value_constant": (_one(None, None), FLAT),
    "no_value_in_a_sample": (_one(None, _array(3)), FLAT),
    "no_value_at_a_time": (_two((None, _array(3)), (None, _array(4))), FLAT),
    "node_constant": (_one(None, None, name="Node"), set()),
    "node_in_some_samples": (_one(None, MISSING, name="Node"), FLAT),
    "missing_array": (_one(_array(3), MISSING), {"hf_datasets"}),
    # plaid 1.1.0 reads any "__" of a zarr key as "/". Constants are not zarr keys.
    "double_underscore": (_one(_array(3), _array(3, start=1), name="a__b"), {"zarr"}),
    "double_underscore_constant": (_one(_array(3), _array(3), name="a__b"), set()),
    "double_underscore_constant_with_variable_times": (
        [{0.0: {"a__b": _array(3)}}, {1.0: {"a__b": _array(3)}}],
        {"zarr"},
    ),
    "first_underscore": (_one(_array(3), _array(3, start=1), name="_a"), set()),
    "last_underscore": (_one(_array(3), _array(3, start=1), name="a_"), set()),
    "last_underscore_with_variable_times": (
        [{0.0: {"a_": _array(3)}}, {1.0: {"a_": _array(3)}}],
        {"zarr"},
    ),
    "missing_array_at_a_time": ([{0.0: {"x": _array(3)}, 1.0: {}}] * 2, set()),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES)
def test_version_written_only_for_new_storage(tmp_path, backend, case):
    samples, new_backends = CASES[case]
    _save(tmp_path / "ds", samples, backend)
    expected = FORMAT_VERSION if backend in new_backends else None
    assert _version(tmp_path / "ds") == expected
    init_from_disk(tmp_path / "ds")


@pytest.mark.parametrize("backend", BACKENDS)
def test_version_with_an_underscore_before_a_child(tmp_path, backend):
    """The zarr key ``B___Zone`` is read as ``B/_Zone`` by plaid 1.1.0."""
    samples = []
    for size in (3, 4):
        sample = Sample()
        sample.init_base(2, 2, "B_")
        sample.init_zone(np.array([[size, 0, 0]]), zone="Zone", base="B_")
        samples.append(sample)
    ids = {"train": [0, 1]}
    save_to_disk(tmp_path / "ds", samples.__getitem__, ids, backend=backend)
    expected = FORMAT_VERSION if backend == "zarr" else None
    assert _version(tmp_path / "ds") == expected


@pytest.mark.parametrize("backend", sorted(FLAT))
@pytest.mark.parametrize(
    ("first", "second", "is_new"),
    [
        (_array(3), MISSING, False),  # nothing is stored for a missing array
        (_array(3), None, True),
    ],
)
def test_version_with_a_feature_in_one_split(tmp_path, backend, first, second, is_new):
    samples = _one(first, first, second, second)
    ids = {"train": [0, 1], "test": [2, 3]}
    save_to_disk(tmp_path / "ds", _Constructor(samples), ids, backend=backend)
    assert _version(tmp_path / "ds") == (FORMAT_VERSION if is_new else None)


@pytest.mark.parametrize("backend", sorted(FLAT))
def test_version_written_in_parallel(tmp_path, backend):
    _save(tmp_path / "ds", NEW[:1] + NEW[1:] * 3, backend, num_proc=2)
    assert _version(tmp_path / "ds") == FORMAT_VERSION


def test_version_is_not_inherited(tmp_path):
    infos = Infos(owner="me", license="mit", format_version=FORMAT_VERSION)
    _save(tmp_path / "ds", PLAIN, "zarr", infos=infos)
    assert _version(tmp_path / "ds") is None


# ------------------------------------------------------
# Reading
# ------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_newer_version_is_refused(tmp_path, backend):
    path = tmp_path / "ds"
    _save(path, PLAIN, backend)
    data = yaml.safe_load((path / "infos.yaml").read_text())
    # The unknown field must not hide the reason.
    data |= {"format_version": FORMAT_VERSION + 1, "future_field": 1}
    (path / "infos.yaml").write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError, match="please upgrade plaid"):
        init_from_disk(path)
    messages = [m for m in check_dataset(path).messages if m.severity == "error"]
    assert [m.code for m in messages] == ["INFOS_READ_ERROR"]
    assert "please upgrade plaid" in messages[0].message


def test_truncated_infos_are_refused(tmp_path):
    _save(tmp_path / "ds", NEW, "zarr")
    path = tmp_path / "ds" / "infos.yaml"
    text = path.read_text()
    end = text.index("storage_backend")
    assert text.index("format_version") < end
    path.write_text(text[:end])
    with pytest.raises(ValueError, match="storage_backend"):
        init_from_disk(tmp_path / "ds")


# ------------------------------------------------------
# Copies
# ------------------------------------------------------


def test_version_survives_split_addition(tmp_path):
    _save(tmp_path / "ds", NEW, "zarr")
    infos = load_infos_from_disk(tmp_path / "ds")
    infos.num_samples = {**infos.num_samples, "new": 1}
    save_infos_to_disk(tmp_path / "ds", infos)
    assert _version(tmp_path / "ds") == FORMAT_VERSION


def test_version_survives_push_and_download(tmp_path, monkeypatch):
    source = tmp_path / "source"
    _save(source, NEW, "zarr")
    uploaded = {}

    def upload_file(_api, *, path_or_fileobj, path_in_repo, **_):
        if path_in_repo == "infos.yaml":
            uploaded[path_in_repo] = path_or_fileobj.read()

    monkeypatch.setattr(HfApi, "list_repo_files", lambda *_, **__: [])
    monkeypatch.setattr(HfApi, "upload_file", upload_file)
    monkeypatch.setattr(HfApi, "upload_folder", lambda *_, **__: None)
    backend = SimpleNamespace(
        push_local_to_hub=lambda *_, **__: None,
        configure_dataset_card=lambda *_: None,
        download_from_hub=lambda *_: None,
    )
    monkeypatch.setattr(storage_writer, "get_backend", lambda _: backend)
    push_to_hub("org/ds", source)
    assert yaml.safe_load(uploaded["infos.yaml"])["format_version"] == FORMAT_VERSION

    monkeypatch.setattr(storage_reader, "get_backend", lambda _: backend)
    monkeypatch.setattr(
        storage_reader, "load_infos_from_hub", lambda _: load_infos_from_disk(source)
    )
    monkeypatch.setattr(
        storage_reader, "load_problem_definitions_from_hub", lambda _: None
    )
    monkeypatch.setattr(
        storage_reader,
        "load_metadata_from_hub",
        lambda _: storage_reader.load_metadata_from_disk(source),
    )
    storage_reader.download_from_hub("org/ds", tmp_path / "copy")
    assert _version(tmp_path / "copy") == FORMAT_VERSION


@pytest.mark.parametrize("backend", sorted(FLAT))
def test_tools_recompute_version(tmp_path, backend):
    plain, new = tmp_path / "plain", tmp_path / "new"
    _save(plain, _one(_chars("a"), _chars("b")), backend)
    _save(new, NEW, backend)

    for name, sources in {"last": [plain, new], "first": [new, plain]}.items():
        merge(sources, tmp_path / name)
        assert _version(tmp_path / name) == FORMAT_VERSION
    partition(new, tmp_path / "partition", counts=["a=1", "b=1"])
    assert _version(tmp_path / "partition") == FORMAT_VERSION
    subset(new, tmp_path / "accented", select=["train:0"])
    assert _version(tmp_path / "accented") == FORMAT_VERSION
    subset(new, tmp_path / "ascii", select=["train:1"])
    # A text is always variable in a single sample, which plaid 1.1.0 misreads in zarr.
    expected = FORMAT_VERSION if backend == "zarr" else None
    assert _version(tmp_path / "ascii") == expected
    subset(new, tmp_path / "cgns", backend="cgns")
    assert _version(tmp_path / "cgns") is None


def test_check_accepts_version(tmp_path):
    _save(tmp_path / "ds", NEW, "zarr")
    assert not check_dataset(tmp_path / "ds").has_errors()


def test_serve_sends_version(tmp_path):
    _save(tmp_path / "ds", NEW, "zarr")
    infos = ServeContext.get_infos(str(tmp_path / "ds"))
    assert json.loads(json.dumps(infos))["format_version"] == FORMAT_VERSION
