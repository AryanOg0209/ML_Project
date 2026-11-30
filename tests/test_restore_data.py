"""Restore-command checks using small synthetic files."""
import zipfile
from hashlib import sha256

import pytest

from src import restore_data


@pytest.fixture
def project(monkeypatch, tmp_path):
    content = b"verified data"
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"path,bytes,sha256\ndata/a.parquet,{len(content)},{sha256(content).hexdigest()}\n")
    monkeypatch.setattr(restore_data, "ROOT", tmp_path)
    monkeypatch.setattr(restore_data, "MANIFEST", manifest)
    return tmp_path, content


def package(folder, entries):
    path = folder / "data.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return path


def test_runtime_restore_installs_once_and_accepts_windows_paths(project):
    root, content = project
    archive = package(root, [("data\\a.parquet", content), ("notes.txt", b"ignored")])
    restore_data.runtime(archive)
    restore_data.runtime(archive)
    restore_data.check()
    assert (root / "data/a.parquet").read_bytes() == content
    assert not (root / "notes.txt").exists()


@pytest.mark.parametrize("entries", [
    [("data/a.parquet", b"tampered data")],
    [("data/a.parquet", b"short")],
    [("other.parquet", b"verified data")],
    [("../a.parquet", b"verified data"), ("data/a.parquet", b"verified data")],
])
def test_runtime_restore_rejects_bad_archives_without_installing(project, entries):
    root, _ = project
    with pytest.raises(SystemExit):
        restore_data.runtime(package(root, entries))
    assert not (root / "data").exists()


def test_runtime_restore_never_replaces_a_different_file(project):
    root, content = project
    (root / "data").mkdir()
    (root / "data/a.parquet").write_bytes(b"keep me")
    with pytest.raises(SystemExit):
        restore_data.runtime(package(root, [("data/a.parquet", content)]))
    assert (root / "data/a.parquet").read_bytes() == b"keep me"
