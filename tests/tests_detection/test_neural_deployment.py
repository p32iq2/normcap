import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from normcap.detection.ocr.nemotron import deployment, hardware, models


@pytest.fixture
def target(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setitem(
        models.FILES, "charset.txt", hashlib.sha256(b"chars").hexdigest()
    )
    return tmp_path / "cache" / "device-1"


def publish_fixture(target, *, missing=None):
    root = deployment.location(target)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "models"
        for name in deployment.ARTIFACTS:
            if name == missing:
                continue
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"chars" if name == "charset.txt" else b"fixture")
        deployment.publish(stage, target)


def test_failed_rebuild_keeps_active_pair(target):
    publish_fixture(target)
    first = deployment.resolve(target)
    assert not target.exists()
    assert not models.directory().exists()
    with pytest.raises(FileNotFoundError):
        publish_fixture(target, missing=models.RECOGNIZER + ".onnx")
    assert deployment.resolve(target) == first
    publish_fixture(target)
    assert deployment.resolve(target) != first
    with pytest.raises(hardware.AccelerationError, match="prepare build"):
        deployment.resolve(target.with_name("device-2"))


@pytest.mark.parametrize("name", [*deployment.ARTIFACTS, "manifest.json"])
def test_integrity(target, name):
    publish_fixture(target)
    (deployment.resolve(target) / name).write_bytes(b"damaged")
    with pytest.raises(hardware.AccelerationError, match="prepare build"):
        deployment.resolve(target)


def test_manifest_target_must_match(target):
    publish_fixture(target)
    path = deployment.resolve(target) / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["target"] = "other"
    path.write_text(json.dumps(manifest))
    with pytest.raises(hardware.AccelerationError, match="Incompatible"):
        deployment.resolve(target)
