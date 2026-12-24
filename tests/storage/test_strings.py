"""Texts that a storage backend cannot keep are refused, the others round-trip."""

import numpy as np
import pytest

from plaid.containers.sample import Sample
from plaid.storage import init_from_disk, save_to_disk
from plaid.storage.common.bridge import encode_strings

BACKENDS = ["cgns", "zarr", "hf_datasets"]
FLAT_BACKENDS = ["zarr", "hf_datasets"]
CHARS_2D = np.array([[b"a", b"b"], [b"", b"d"]], dtype="S1")


def _chars(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="S1")


def _sample(index: int, value: np.ndarray, times: tuple = (0.0,)) -> Sample:
    sample = Sample()
    for time in times:
        sample.init_base(2, 2, "Base", time=time)
        sample.add_global("sample_index", index, time=time)
        sample.add_global("text", 0.0, time=time)
        # As in a tree read from a file, without the conversions of `add_global`.
        base = next(n for n in sample.data[time][2] if n[0] == "Global")
        next(n for n in base[2] if n[0] == "text")[1] = value
    return sample


class _Constructor:
    """Picklable sample constructor."""

    def __init__(self, values, times=(0.0,)):
        self.values = values
        self.times = times

    def __call__(self, index):
        return _sample(index, self.values[index], self.times)


def _save(path, values, backend, times=(0.0,), **kwargs):
    ids = {"train": list(range(len(values)))}
    save_to_disk(path, _Constructor(values, times), ids, backend=backend, **kwargs)


def _roundtrip(path, values, backend, times=(0.0,)) -> list[np.ndarray]:
    """Write the values and read them back, at the last time."""
    _save(path, values, backend, times)
    datasets, converters = init_from_disk(path)
    return [
        converters["train"]
        .to_plaid(datasets["train"], i)
        .get_feature_by_path("Global/text", time=times[-1])
        for i in range(len(values))
    ]


def _assert_same(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        assert a.dtype == e.dtype
        np.testing.assert_array_equal(a, e)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("times", [(0.0,), (0.0, 1.0)])
@pytest.mark.parametrize("text", ["abc", "a b\n", " ", "", "été à Noël"])
def test_text_roundtrip(tmp_path, backend, constant, times, text):
    values = [_chars(text.encode()), _chars((text if constant else "other").encode())]
    actual = _roundtrip(tmp_path / "ds", values, backend, times)
    if text == "" and backend == "cgns":  # CGNS has no empty array
        assert actual[0] is None
        actual, values = actual[1:], values[1:]
        if constant:
            return
    _assert_same(actual, values)


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize("raw", [b"abc\0", b"abc\0\0\0", b"\0\0"])
def test_nul_padding_is_stripped(tmp_path, backend, constant, raw):
    values = [_chars(raw), _chars(raw if constant else b"other")]
    actual = _roundtrip(tmp_path / "ds", values, backend)
    _assert_same(actual, [_chars(v.tobytes().rstrip(b"\0")) for v in values])


@pytest.mark.parametrize("raw", [b"ab\0cd", b"\0abc", b"abc\0", b"\xe9"])
def test_cgns_keeps_any_bytes(tmp_path, raw):
    values = [_chars(raw), _chars(b"other")]
    _assert_same(_roundtrip(tmp_path / "ds", values, "cgns"), values)


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
@pytest.mark.parametrize(
    "value",
    [
        _chars(b"ab\0cd"),
        _chars(b"\0abc"),
        _chars(b"\xe9"),
        np.array(["first", "second"]),
    ],
    ids=["nul", "leading_nul", "latin1", "several_strings"],
)
def test_lossy_text_rejected(tmp_path, backend, constant, value, num_proc):
    values = [value, value if constant else value[::-1]]
    if value.dtype.kind == "S" and not constant:
        values[1] = _chars(b"other")

    with pytest.raises(ValueError, match="'Global/text'"):
        _save(tmp_path / "ds", values, backend, num_proc=num_proc)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("backend", FLAT_BACKENDS)
@pytest.mark.parametrize(
    "value",
    [np.array(["ab\0cd"]), np.array([["a", "b"]]), np.array([b"hello", b"yo"])],
    ids=["nul", "strings_2d", "long_bytes"],
)
def test_lossy_constant_rejected(tmp_path, backend, value):
    with pytest.raises(ValueError, match="'Global/text'"):
        _save(tmp_path / "ds", [value, value], backend)
    assert list(tmp_path.iterdir()) == []


# Zarr has no stable format for these bytes yet.
@pytest.mark.filterwarnings("ignore:The data type .NullTerminatedBytes")
def test_varying_values_kept_by_one_backend(tmp_path):
    long_bytes = [np.array([b"hello", b"yo"]), np.array([b"hello", b"you"])]
    _assert_same(_roundtrip(tmp_path / "zarr", long_bytes, "zarr"), long_bytes)

    texts = ["ab\0cd", "other"]
    actual = _roundtrip(tmp_path / "hf", [np.array([t]) for t in texts], "hf_datasets")
    _assert_same(actual, [_chars(t.encode()) for t in texts])


def test_varying_strings_with_separator_rejected(tmp_path):
    values = [np.array(["ab\0cd"]), np.array(["other"])]
    with pytest.raises(ValueError, match="'Global/text'.*NUL"):
        _save(tmp_path / "ds", values, "zarr")
    assert list(tmp_path.iterdir()) == []


def test_encode_strings_rejects_separator():
    with pytest.raises(ValueError, match="NUL"):
        encode_strings(np.array(["abc", "ab\0cd"]))


# Zarr has no stable format for these bytes yet.
@pytest.mark.filterwarnings("ignore:The data type .NullTerminatedBytes")
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("constant", [True, False])
def test_2d_characters(tmp_path, backend, constant):
    values = [CHARS_2D, CHARS_2D if constant else CHARS_2D[::-1].copy()]
    if backend == "hf_datasets" and not constant:
        with pytest.raises(ValueError, match="'Global/text'.*'zarr' or 'cgns'"):
            _save(tmp_path / "ds", values, backend)
        assert list(tmp_path.iterdir()) == []
    else:
        _assert_same(_roundtrip(tmp_path / "ds", values, backend), values)


@pytest.mark.parametrize(
    ("backend", "value"),
    [
        ("zarr", _chars(b"ab\0cd")),
        ("hf_datasets", _chars(b"ab\0cd")),
        ("hf_datasets", CHARS_2D),
    ],
)
def test_refusal_keeps_existing_dataset(tmp_path, backend, value):
    path = tmp_path / "ds"
    _save(path, [_chars(b"abc"), _chars(b"other")], backend)

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(ValueError, match="'Global/text'"):
        _save(path, [value, value[::-1].copy()], backend, overwrite=True)
    assert snapshot() == before
