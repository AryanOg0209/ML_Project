"""Verify receipts recorded on Windows from any checkout, without rewriting them."""
from hashlib import sha256
from pathlib import Path

TEXT_SUFFIXES = {".csv", ".json", ".md", ".txt"}


def artifact_path(value):
    """Read a manifest path recorded with either separator."""
    return Path(str(value).replace("\\", "/"))


def matches_digest(path, expected):
    """Match exact bytes or, for text, the same content with LF or CRLF endings."""
    path = Path(path)
    content = path.read_bytes()
    if sha256(content).hexdigest() == expected:
        return True
    if path.suffix.lower() not in TEXT_SUFFIXES:
        return False
    lf = content.replace(b"\r\n", b"\n")
    return expected in {sha256(lf).hexdigest(), sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}
