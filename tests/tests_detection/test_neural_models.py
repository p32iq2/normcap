import hashlib
import io

import pytest

from normcap.detection.ocr.nemotron import models


def test_install_is_explicit_and_atomic(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(
        models, "FILES", {"charset.txt": hashlib.sha256(b"abc").hexdigest()}
    )
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(b"abc" if len(calls) == 1 else b"corrupt")

    monkeypatch.setattr(models.urllib.request, "urlopen", download)
    with pytest.raises(RuntimeError, match="--install"):
        models.verify()
    path = models.verify(install=True) / "charset.txt"
    models.verify()
    models.verify(install=True)
    assert len(calls) == 1
    assert models.NVIDIA in calls[0]
    path.write_bytes(b"damaged")
    with pytest.raises(RuntimeError, match="SHA-256"):
        models.verify(install=True)
    assert path.read_bytes() == b"damaged"
