"""Resolve verified EP context models independently of the compiler cache."""

import hashlib
import json
import uuid
from pathlib import Path

from normcap.detection.ocr.nemotron import models
from normcap.detection.ocr.nemotron.hardware import AccelerationError

NETWORKS = (models.DETECTOR, models.RECOGNIZER)
REPORT = "vitisai_ep_report.json"
ARTIFACTS = (
    "charset.txt",
    *(name for stem in NETWORKS for name in (stem + ".onnx", stem + "/" + REPORT)),
)
BUILD = "python -m normcap.detection.ocr.nemotron.prepare build"


def location(cache: Path) -> Path:
    # XDG cache cleanup must never remove installed models.
    return models.directory().parent / "compiled" / cache.name


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(stage: Path, cache: Path) -> None:
    """Publish a complete, tested pair atomically, keeping the prior pair on error."""
    root = location(cache)
    checksums = {name: _digest(stage / name) for name in ARTIFACTS}
    if checksums["charset.txt"] != models.FILES["charset.txt"]:
        raise AccelerationError("Deployment vocabulary differs from NVIDIA's charset.")
    manifest = {"target": cache.name, "sha256": checksums}
    (stage / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    generation = root / uuid.uuid4().hex
    stage.rename(generation)
    link = stage.parent / "current"
    link.symlink_to(generation.name, target_is_directory=True)
    link.replace(root / "current")


def _validate(root: Path, target: str) -> Path:
    path = (root / "current").resolve(strict=True)
    if path.parent != root.resolve():
        raise ValueError("Unexpected deployment location")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    if manifest["target"] != target:
        raise ValueError("Incompatible deployment target")
    checksums = manifest["sha256"]
    if checksums["charset.txt"] != models.FILES["charset.txt"]:
        raise ValueError("Incompatible vocabulary")
    for name in ARTIFACTS:
        if not models.matches(path / name, checksums[name]):
            raise ValueError(f"Damaged deployment file {name}")
    return path


def resolve(cache: Path) -> Path:
    try:
        return _validate(location(cache), cache.name)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise AccelerationError(
            f"Cannot load compiled Nemotron OCR: {exc}. "
            f"Run {BUILD} in the build environment."
        ) from exc
