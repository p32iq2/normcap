"""One local model lifetime. Read one RGB selection at a time, then block on stdin."""

import json
import os
import sys
from typing import TextIO


def serve(output: TextIO, *, npu: bool) -> None:
    import numpy as np

    from normcap.detection.ocr.nemotron.pipeline import Pipeline

    pipeline = Pipeline(npu=npu)
    while header := sys.stdin.buffer.readline():
        width, height, stride = map(int, header.split())
        pixels = sys.stdin.buffer.read(height * stride)
        rows = np.frombuffer(pixels, np.uint8).reshape(height, stride)
        text = pipeline.read(rows[:, : width * 3].reshape(height, width, 3))
        del rows, pixels
        status = "CPU"
        if npu:
            status = (
                f"Detector: {pipeline.detector.evidence}\n"
                f"Recognizer: {pipeline.recognizer.evidence or 'not run'}"
            )
        print(json.dumps({"text": text, "status": status}), file=output, flush=True)
        del text


def main() -> None:
    # Keep native ORT/compiler log messages out of the line-delimited protocol.
    with os.fdopen(os.dup(1), "w", encoding="utf8") as pipe:
        os.dup2(2, 1)
        try:
            serve(pipe, npu=sys.argv[1] == "npu")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, ImportError):
                message += ". Install Nemotron dependencies in the active environment."
            print(json.dumps({"error": message}), file=pipe, flush=True)


if __name__ == "__main__":
    main()
