from unittest.mock import Mock

import pytest

import plaid.storage.hf_datasets.reader as hf_datasets_reader


@pytest.mark.parametrize("user_dir", [False, True])
def test_hf_datasets_download_datasetdict_split_download(
    monkeypatch, tmp_path, user_dir
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    local_dir = "~/local" if user_dir else str(tmp_path / "local")
    fake__split_download = Mock()

    monkeypatch.setattr(
        hf_datasets_reader,
        "snapshot_download",
        lambda *_, **__: None,
    )
    monkeypatch.setattr(
        hf_datasets_reader,
        "_split_download",
        fake__split_download,
    )

    result = hf_datasets_reader.download_datasetdict_from_hub("dummy/repo", local_dir)

    fake__split_download.assert_called_once()
    assert fake__split_download.call_args.kwargs["output_folder"] == tmp_path / "local"
    assert result == tmp_path / "local"
