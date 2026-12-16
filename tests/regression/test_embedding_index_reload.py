"""The embedding index reloads when it is rebuilt, without an api restart.

It used to be read once per process, so "Find more faces" never saw faces
added after the container started. Now a new faces_meta.json mtime means a new
index; a pair whose lengths disagree is refused, the old one kept, and not
read again.
"""
import json
import os

import numpy as np
import pytest

from app.routers import faces


@pytest.fixture
def index_files(tmp_path, monkeypatch):
    npy, meta = tmp_path / "embeddings.npy", tmp_path / "faces_meta.json"
    monkeypatch.setattr(faces, "EMBEDDINGS_NPY", npy)
    monkeypatch.setattr(faces, "FACES_META_FILE", meta)
    for name, value in [("_emb_matrix", None), ("_emb_meta", None),
                        ("_emb_lookup", None), ("_emb_mtime", 0.0),
                        ("_emb_bad_mtime", None)]:
        monkeypatch.setattr(faces, name, value)

    def write(rows, meta_rows=None, mtime=None):
        np.save(str(npy), np.ones((rows, 4), dtype=np.float32))
        meta.write_text(json.dumps([
            {"photo_path": f"archive/p{i}.jpg", "face_index": 0}
            for i in range(rows if meta_rows is None else meta_rows)
        ]))
        if mtime is not None:
            os.utime(meta, (mtime, mtime))
    return write


def test_missing_files_mean_no_index(index_files):
    assert faces._load_embedding_index() == (None, None, None)


def test_rebuilt_index_is_picked_up(index_files):
    index_files(2, mtime=1000)
    matrix, _, lookup = faces._load_embedding_index()
    assert matrix.shape[0] == 2

    index_files(3, mtime=2000)
    matrix, meta, lookup = faces._load_embedding_index()
    assert matrix.shape[0] == 3 and len(meta) == 3
    assert lookup[("archive/p2.jpg", 0)] == 2


def test_unchanged_index_is_not_reread(index_files, monkeypatch):
    index_files(2, mtime=1000)
    first = faces._load_embedding_index()
    monkeypatch.setattr(np, "load",
                        lambda *a, **k: pytest.fail("re-read an unchanged index"))
    assert faces._load_embedding_index()[0] is first[0]


def test_mismatched_pair_keeps_old_index_and_is_not_reread(index_files, monkeypatch):
    index_files(2, mtime=1000)
    old = faces._load_embedding_index()[0]

    index_files(3, meta_rows=2, mtime=2000)
    assert faces._load_embedding_index()[0] is old

    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("re-read a bad pair"))
    assert faces._load_embedding_index()[0] is old


def test_mismatched_pair_with_nothing_loaded_means_no_index(index_files):
    index_files(3, meta_rows=2, mtime=1000)
    assert faces._load_embedding_index() == (None, None, None)
