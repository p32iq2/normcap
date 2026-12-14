"""Validate CPU OCR, compile AMD contexts, or test the deployed NPU pair."""

import argparse
import importlib
import json
import multiprocessing
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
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
    options.intra_op_num_threads = 6
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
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
    report.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(cache / source.stem / deployment.REPORT, report)


def _cached_network(source: Path, cache: Path) -> Path:
    """Keep independent compiler work and logs for each network across retries."""
    work = cache / source.stem
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    stage = work / "context"
    stage.mkdir(exist_ok=True)
    output = stage / source.name
    report = stage / source.stem / deployment.REPORT
    stamp = stage / "sha256.json"
    try:
        checksums = json.loads(stamp.read_text())
        expected = {source.name, str(report.relative_to(stage))}
        if (
            isinstance(checksums, dict)
            and set(checksums) == expected
            and all(
                models.matches(stage / name, sha) for name, sha in checksums.items()
            )
        ):
            check_context(output)
            return stage
    except (OSError, ValueError, TypeError):
        pass  # Incomplete work is reusable only through AMD's compiler cache.
    # ORT refuses to regenerate a leftover context, even after failed loading.
    output.unlink(missing_ok=True)
    os.chdir(work)
    os.environ["XLNX_ONNX_EP_REPORT_FILE"] = deployment.REPORT
    log_path = work / "compile.log"
    if log_path.exists():
        log_path.replace(work / "previous-compile.log")
    with log_path.open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        compile_network(source, stage, work / "compiler")
    checksums = {
        str(path.relative_to(stage)): models.sha256(path) for path in (output, report)
    }
    stamp.write_text(json.dumps(checksums))
    return stage


def compile_pair(source: Path, stage: Path, cache: Path, jobs: int) -> None:
    # Spawned processes isolate AMD's native compiler state and working files.
    # Both inherit the already-authorized limit and run as the desktop account.
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            name: pool.submit(
                _cached_network, source / (name + ".onnx"), cache / "build"
            )
            for name in deployment.NETWORKS
        }
        for name, future in futures.items():
            try:
                compiled = future.result()
            except Exception as exc:
                raise AccelerationError(
                    f"Compilation failed for {name}. "
                    f"Inspect {cache / 'build' / name / 'compile.log'}. {exc}"
                ) from exc
            shutil.copyfile(compiled / (name + ".onnx"), stage / (name + ".onnx"))
            shutil.copytree(compiled / name, stage / name)


def build(*, jobs: int = 1) -> None:
    try:
        importlib.import_module("onnx")
    except ImportError as exc:
        raise AccelerationError(
            "Compilation requires the ONNX parser. Use the build environment "
            "with onnx installed. The runtime environment can still run OCR."
        ) from exc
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
        compile_pair(source, stage, cache, jobs)
        smoke(npu=True, staging=stage)
        deployment.publish(stage, cache)
    print("Installed", deployment.resolve(cache))  # noqa: T201


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cpu", "build", "verify"))
    parser.add_argument(
        "--jobs",
        type=int,
        choices=(1, 2),
        default=1,
        help="Compile the two networks in separate CPU processes",
    )
    args = parser.parse_args()
    action = args.action
    try:
        if action == "build":
            build(jobs=args.jobs)
        else:
            smoke(npu=action == "verify")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
