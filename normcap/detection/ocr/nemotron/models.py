"""Install the static AMD exports explicitly. Never fetch anything during OCR."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

REVISION = "74973357e2129fdb36bff769f21a698a4154f748"
NVIDIA = "0e83e83f17943524b90afa6c0fd82ac2bc1a40ca"
BASE = (
    f"https://media.githubusercontent.com/media/amd/RyzenAI-SW/{REVISION}/"
    "CNN-examples/Nemotron-OCR-V2/Models/"
)
DETECTOR = "nvidia-nemotron-ocr-v2-detector-english_1x3x1024x1024"
RECOGNIZER = "nvidia-nemotron-ocr-v2-recognizer-english_1x128x8x32"
# SHA-256 from the pinned Git LFS pointers and NVIDIA's matching UTF-8 vocabulary.
FILES = {
    DETECTOR
    + ".onnx": "7486af4868a6655ac82097ae75e21e55522d63046fff9221c47f000d2d01b41f",
    DETECTOR
    + ".data": "5e7267fb9e99b59d818dd1c32e3b6a165c5a7c83c2bb61b7ac170a05b09233b9",
    RECOGNIZER
    + ".onnx": "ba9fe6e899c91d6ab8ec5ce527b59d9c7e9d7e1f65cd668983207cbbdae0f76e",
    RECOGNIZER
    + ".data": "a67e9df49be0939121fb1bb64eb9c79e296c638ac5f2f6f401809e45b94ece23",
    "charset.txt": "ea89947d742839d79ce860477b4bdb110cf9d74bb2f424ae2cf46ced688bae21",
}


def directory() -> Path:
    root = os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(root) / "normcap/nemotron" / REVISION


def source(name: str) -> str:
    if name == "charset.txt":
        return (
            "https://huggingface.co/nvidia/nemotron-ocr-v2/"
            f"resolve/{NVIDIA}/v2_english/charset.txt"
        )
    return BASE + name.split("_", maxsplit=1)[0] + "/" + name


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matches(path: Path, expected: str) -> bool:
    return path.is_file() and sha256(path) == expected


def verify(*, install: bool = False) -> Path:
    root = directory()
    for name, digest in FILES.items():
        target = root / name
        if matches(target, digest):
            continue
        if not install:
            raise RuntimeError(
                f"Missing or corrupt {target}. Run "
                "python -m normcap.detection.ocr.nemotron.models --install"
            )
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / name
            with (
                urllib.request.urlopen(source(name), timeout=90) as response,  # noqa: S310
                path.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            if not matches(path, digest):
                raise RuntimeError(f"SHA-256 mismatch for {name}. Download discarded.")
            path.replace(target)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install", action="store_true", help="Download missing or damaged files"
    )
    try:
        print("Verified", verify(install=parser.parse_args().install))  # noqa: T201
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))
