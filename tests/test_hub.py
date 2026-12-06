"""Hub upload logic against a fake API (no network, no token needed)."""
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("huggingface_hub")

from transformer_nmt.hub import BackgroundUploader, HubError, upload_and_verify  # noqa: E402


class FakeApi:
    """Stores committed files in memory; `corrupt` truncates one path to simulate a bad upload."""

    def __init__(self, corrupt=None):
        self.files, self.corrupt = {}, corrupt

    def create_commit(self, repo, ops, commit_message):
        for op in ops:
            data = open(op.path_or_fileobj, "rb").read()
            self.files[op.path_in_repo] = data[:-1] if op.path_in_repo == self.corrupt else data
        return SimpleNamespace(oid="abc", commit_url="https://hf.co/commit/abc")

    def get_paths_info(self, repo, paths, revision=None):
        return [SimpleNamespace(path=p, size=len(self.files[p]), lfs=None) for p in paths if p in self.files]


def _write(tmp_path, name, nbytes):
    p = tmp_path / name
    p.write_bytes(os.urandom(nbytes))
    return str(p)


def test_upload_and_verify_ok(tmp_path):
    a, b = _write(tmp_path, "averaged.pt", 1000), _write(tmp_path, "spm.model", 10)
    api = FakeApi()
    uploaded, url = upload_and_verify(api, "u/r", {a: "averaged.pt", b: "spm.model"}, prefix="final/")
    assert uploaded == [("final/averaged.pt", 1000), ("final/spm.model", 10)]
    assert set(api.files) == {"final/averaged.pt", "final/spm.model"}


def test_upload_and_verify_detects_size_mismatch(tmp_path):
    a = _write(tmp_path, "averaged.pt", 1000)
    with pytest.raises(HubError, match="size"):
        upload_and_verify(FakeApi(corrupt="averaged.pt"), "u/r", {a: "averaged.pt"})


def test_upload_and_verify_missing_local_file(tmp_path):
    with pytest.raises(HubError, match="not found"):
        upload_and_verify(FakeApi(), "u/r", {str(tmp_path / "nope.pt"): "nope.pt"})


def test_background_uploader_snapshots_and_cleans_up(tmp_path, capsys):
    ck = _write(tmp_path, "checkpoint_step0001400.pt", 500)
    api = FakeApi()
    up = BackgroundUploader(api, "u/r")
    up.submit({ck: "checkpoints/latest.pt"}, "step 1400")
    up.wait()
    assert len(api.files["checkpoints/latest.pt"]) == 500
    assert not any(n.endswith(".uploading") for n in os.listdir(tmp_path))
    assert "verified" in capsys.readouterr().out


def test_background_uploader_never_raises(tmp_path, capsys):
    ck = _write(tmp_path, "checkpoint_step0001400.pt", 500)
    up = BackgroundUploader(FakeApi(corrupt="checkpoints/latest.pt"), "u/r")
    up.submit({ck: "checkpoints/latest.pt"}, "step 1400")
    up.wait()
    assert "WARNING" in capsys.readouterr().out
