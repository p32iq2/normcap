"""Offline comparative benchmark. Run one engine per fresh process."""

import argparse
import json
import resource
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6 import QtGui

from tests.integration.testcases import testcases


def cases() -> Iterator[tuple[str, QtGui.QImage, str]]:
    samples = [
        (
            "terminal",
            "$ git status\nOn branch main\nnothing to commit, working tree clean",
            14,
        ),
        ("code", "def greet(name):\n    return name.upper()", 16),
        (
            "website",
            "Search results\nPrivacy and security\nRead the documentation.",
            13,
        ),
        ("document", "The quick brown fox jumps over the lazy dog.", 20),
        ("small", "Small print: 12345", 10),
        ("scale-200", "Small print: 12345", 20),
        (
            "wide",
            (
                "This is a long line of text with many words across the desktop. " * 4
            ).strip(),
            16,
        ),
        ("identifier", "abcdefghijklmnopqrstuvwxyz0123456789", 16),
        ("accents", "Café déjà vu!", 24),
    ]
    for name, text, size in samples:
        dark = name in {"terminal", "code"}
        font = (
            "DejaVuSansMono.ttf" if dark or name == "identifier" else "DejaVuSans.ttf"
        )
        face = ImageFont.truetype(font, size)
        lines = text.splitlines()
        width = int(max(face.getlength(line) for line in lines)) + 30
        height = 2 * size * len(lines) + 10
        image = Image.new("RGB", (width, height), "black" if dark else "white")
        for i, line in enumerate(lines):
            ImageDraw.Draw(image).text(
                (15, 5 + size * 2 * i),
                line,
                font=face,
                fill="white" if dark else "black",
            )
        yield (
            name,
            QtGui.QImage(
                image.tobytes(),
                width,
                height,
                width * 3,
                QtGui.QImage.Format.Format_RGB888,
            ).copy(),
            text,
        )
    # Upstream expects URL rewriting and paragraph reflow. Score the visible
    # characters and line wraps here so both raw OCR paths have the same target.
    references = {
        0: "https://github.com/dynobo/normcap\nwikipedia.de\nwww.python.com\n"
        "https://en.wikipedia.org/wiki/Tesseract\npypi.org/project/lmdiag/",
        6: "‘One small step for Man’\n“Live long and prosper!”\n"  # noqa: RUF001
        '«Open the shuttlebay doors»\n"May the Schwartz™ be with you!"',
        7: testcases[7]
        .expected_text.replace("\n", "\n\n")
        .replace("You check", "You\ncheck")
        .replace("key, and", "key,\nand")
        .replace("rented the", "rented\nthe"),
    }
    for i in (0, 1, 2, 6, 7):
        case = testcases[i]
        yield case.image_path.stem, case.image, references.get(i, case.expected_text)


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(old[j] + 1, row[-1] + 1, old[j - 1] + (x != y)))
    return row[-1]


def rgb(image: QtGui.QImage) -> np.ndarray:
    image = image.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(
        image.height(), image.bytesPerLine()
    )
    return rows[:, : image.width() * 3].reshape(image.height(), image.width(), 3).copy()


def run(engine: str, *, validation: bool = False) -> dict:
    if validation:
        from tests.validation_ocr import cases as validation_cases

        samples = list(validation_cases())
    else:
        samples = list(cases())
    start = time.perf_counter()
    if engine == "tesseract":
        from normcap.detection.ocr.recognize import get_text_from_image

        cmd = shutil.which("tesseract")
        if not cmd:
            raise SystemExit("Install tesseract-ocr with eng data.")

        def read(image: QtGui.QImage) -> str:
            return "\n".join(
                d.text
                for d in get_text_from_image(
                    "eng",
                    image,
                    Path(cmd),
                    parse=False,
                    resize_factor=2,
                    padding_size=80,
                )
            )
    else:
        from normcap.detection.ocr.nemotron.pipeline import Pipeline

        model = Pipeline(npu=engine == "npu")

        def read(image: QtGui.QImage) -> str:
            return model.read(rgb(image))

    loaded = time.perf_counter()
    read(samples[0][1])
    first = time.perf_counter()
    results = {}
    for name, image, expected in samples:
        before = time.perf_counter()
        text = read(image)
        elapsed = time.perf_counter() - before
        results[name] = {
            "s": round(elapsed, 3),
            "errors": distance(expected, text),
            "chars": len(expected),
            "read": text,
        }
    own = resource.getrusage(resource.RUSAGE_SELF)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    report = {
        "engine": engine,
        "suite": "validation" if validation else "development",
        "init_s": round(loaded - start, 3),
        "first_including_init_s": round(first - start, 3),
        "warm_median_s": median(row["s"] for row in results.values()),
        "cer": sum(row["errors"] for row in results.values())
        / sum(row["chars"] for row in results.values()),
        "peak_kib": own.ru_maxrss,
        "child_peak_kib": child.ru_maxrss,
        "cpu_s": own.ru_utime + own.ru_stime + child.ru_utime + child.ru_stime,
        "samples": results,
    }
    if engine == "npu":
        report["detector"] = model.detector.evidence
        report["recognizer"] = model.recognizer.evidence
        if not all((model.detector.evidence, model.recognizer.evidence)):
            raise RuntimeError("Both networks must run on the NPU.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("cpu", "npu", "tesseract"))
    parser.add_argument("--compare-cpu", type=Path)
    parser.add_argument(
        "--validation",
        action="store_true",
        help="Use the additional fixed text/font cases",
    )
    args = parser.parse_args()
    output = run(args.engine, validation=args.validation)
    if args.compare_cpu:
        reference = json.loads(args.compare_cpu.read_text())
        if reference["engine"] != "cpu":
            parser.error("Expected a CPU baseline.")
        if reference.get("suite", "development") != output["suite"]:
            parser.error("The CPU baseline uses a different image suite.")
        for name, sample in output["samples"].items():
            sample["edits_vs_cpu"] = distance(
                reference["samples"][name]["read"], sample["read"]
            )
    print(json.dumps(output, indent=2, ensure_ascii=False))  # noqa: T201
