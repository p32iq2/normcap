"""Run CPU graphs or precompiled AMD BF16 execution contexts."""

import json
import uuid
from pathlib import Path

import numpy as np
import onnxruntime as ort

from normcap.detection.ocr.nemotron.deployment import REPORT
from normcap.detection.ocr.nemotron.hardware import CONFIG, PROVIDER, AccelerationError


def check_execution(report: Path, profile: Path) -> str:
    """Require partition assignment and a completed Vitis AI kernel event."""
    if not report.is_file() or not profile.is_file():
        raise AccelerationError(
            f"Missing AMD report or ORT profile under {report.parent}"
        )
    stats = json.loads(report.read_text(encoding="utf8")).get("deviceStat", [])
    counts = {row["name"].upper(): int(row.get("nodeNum", 0)) for row in stats}
    assigned = sum(counts.get(key, 0) for key in ("DPU", "NPU", "VAIML"))
    events = json.loads(profile.read_text(encoding="utf8"))
    kernels = [
        event
        for event in events
        if event.get("cat") == "Node"
        and event.get("args", {}).get("provider") == PROVIDER
        and event.get("name", "").endswith("_kernel_time")
        and event.get("dur", 0) > 0
    ]
    if not assigned or not kernels:
        raise AccelerationError(
            f"Unverified NPU execution. Inspect {report} and {profile}."
        )
    return (
        f"{assigned} NPU nodes, {counts.get('CPU', 0)} CPU nodes, "
        f"{len(kernels)} Vitis AI kernel events"
    )


class Network:
    def __init__(self, path: Path, cache: Path | None) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 6
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.evidence = ""
        self.directory = None
        if cache is None:
            self.session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
            return

        self.directory = path.parent / path.stem
        self.profiles = cache / "profiles"
        self.profiles.mkdir(parents=True, exist_ok=True, mode=0o700)
        options.enable_profiling = True
        options.profile_file_prefix = str(
            self.profiles / f"{path.stem}-{uuid.uuid4().hex}"
        )
        options.add_session_config_entry("ep.context_enable", "0")
        settings = {"config_file": str(CONFIG)}
        self.session = ort.InferenceSession(
            str(path),
            sess_options=options,
            providers=[PROVIDER],
            provider_options=[settings],
        )
        self.session.disable_fallback()
        if PROVIDER not in self.session.get_providers():
            raise AccelerationError(
                "ORT fell back during Vitis AI initialization. Check Ryzen AI logs."
            )

    def run(self, data: np.ndarray) -> list[np.ndarray]:
        result = self.session.run(None, {"input": data})
        if self.directory and not self.evidence:
            profile = Path(self.session.end_profiling())
            self.evidence = check_execution(self.directory / REPORT, profile)
            profile.replace(self.profiles / f"{self.directory.name}.json")
        return result
