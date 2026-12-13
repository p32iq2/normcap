"""Validate CPU OCR, compile AMD contexts, or test the deployed NPU pair."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from normcap.detection.ocr.nemotron import deployment, hardware, models
from normcap.detection.ocr.nemotron.hardware import AccelerationError
from normcap.detection.ocr.nemotron.pipeline import Pipeline

SAMPLE = "NormCap 2026"


def smoke(*, npu: bool, staging: Path | None = None) -> None:
    """Exercise both graphs without reading the screen or clipboard."""
    image = np.full((72, 320, 3), 255, np.uint8)
    cv2.putText(
        image, SAMPLE, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA
    )
    pipeline = Pipeline(npu=npu, staging=staging)
    text = pipeline.read(image)
    if text != SAMPLE:
        raise AccelerationError(f"Expected {SAMPLE!r}, recognized {text!r}.")
    if npu:
        for name, net in zip(
            deployment.NETWORKS, (pipeline.detector, pipeline.recognizer), strict=True
        ):
            if not net.evidence:
                raise AccelerationError(f"No execution evidence for {name}.")
            print(name, net.evidence, flush=True)  # noqa: T201
    print("NPU" if npu else "CPU", "sample matched", repr(text), flush=True)  # noqa: T201


def check_context(path: Path) -> None:
    # Only the build environment needs the ONNX parser.
    import onnx

    model = onnx.load(path, load_external_data=False)
    if any(t.external_data for t in model.graph.initializer):
        raise AccelerationError(f"{path.name} still references external weights.")
    embedded = False
    for node in model.graph.node:
        if node.op_type != "EPContext" or node.domain != "com.microsoft":
            continue
        attrs = {item.name: item for item in node.attribute}
        if "embed_mode" in attrs and attrs["embed_mode"].i != 1:
            raise AccelerationError(f"{path.name} references an external context.")
        if "ep_cache_context" in attrs and attrs["ep_cache_context"].s:
            embedded = True
    if not embedded:
        raise AccelerationError(f"No embedded EPContext found in {path.name}.")


def compile_network(source: Path, stage: Path, cache: Path) -> None:
    output = stage / source.name
    options = ort.SessionOptions()
    options.add_session_config_entry("ep.context_enable", "1")
    options.add_session_config_entry("ep.context_file_path", str(output))
    options.add_session_config_entry("ep.context_embed_mode", "1")
    settings = {
        "config_file": str(hardware.CONFIG),
        "cache_dir": str(cache),
        "cache_key": source.stem,
        "enable_cache_file_io_in_mem": "0",
    }
    session = ort.InferenceSession(
        str(source),
        sess_options=options,
        providers=[hardware.PROVIDER],
        provider_options=[settings],
    )
    if hardware.PROVIDER not in session.get_providers():
        raise AccelerationError(f"Vitis AI failed to compile {source.name}.")
    del session
    check_context(output)
    report = stage / source.stem / deployment.REPORT
    report.parent.mkdir()
    shutil.copyfile(cache / source.stem / deployment.REPORT, report)


def build() -> None:
    smoke(npu=False)
    cache = hardware.cache_root(hardware.probe(), hardware.runtime_id())
    root = deployment.location(cache)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    source = models.verify()
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "models"
        stage.mkdir()
        shutil.copyfile(source / "charset.txt", stage / "charset.txt")
        # An old report must never qualify a new build. Remove all compiler
        # scratch files before testing that the resulting pair can run alone.
        key = "XLNX_ONNX_EP_REPORT_FILE"
        previous = os.environ.get(key)
        try:
            os.environ[key] = deployment.REPORT
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                for name in deployment.NETWORKS:
                    compile_network(source / (name + ".onnx"), stage, Path(scratch))
        finally:
            if previous is None:
                del os.environ[key]
            else:
                os.environ[key] = previous
        smoke(npu=True, staging=stage)
        deployment.publish(stage, cache)
    print("Installed", deployment.resolve(cache))  # noqa: T201


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cpu", "build", "verify"))
    action = parser.parse_args().action
    try:
        if action == "build":
            build()
        else:
            smoke(npu=action == "verify")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
