"""Linux XDNA 2 and Ryzen AI preflight. No sessions or inference here."""

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

PROVIDER = "VitisAIExecutionProvider"
CONFIG = Path(__file__).with_name("vitisai_config.json")
SYSFS = Path("/sys/class/accel")
XRT_MEMLOCK = 128 * 1024 * 1024


class AccelerationError(RuntimeError):
    """NPU unavailable or unable to prove execution."""


def device_info() -> tuple[str, str]:
    """Return the PCI address and description of an accessible XDNA 2 NPU."""
    for node in SYSFS.glob("accel*"):
        pci = node / "device"
        if (pci / "vendor").read_text().strip() != "0x1022" or (
            pci / "device"
        ).read_text().strip() != "0x17f0":
            continue
        if (pci / "driver").resolve().name != "amdxdna":
            raise AccelerationError("Load the AMD amdxdna kernel driver.")
        firmware = pci / "fw_version"
        if not firmware.exists() or not (version := firmware.read_text().strip()):
            raise AccelerationError(
                "No NPU firmware version. Check linux-firmware and amdxdna."
            )
        path = Path("/dev/accel") / node.name
        detail = f"XDNA 2 (1022:17f0), firmware {version}"
        if not os.access(path, os.R_OK | os.W_OK):
            raise AccelerationError(
                f"{detail}. Check device access to {path} and render group."
            )
        return (
            pci.resolve().name,
            f"{detail}, revision {(pci / 'revision').read_text().strip()}",
        )
    raise AccelerationError("No AMD 1022:17f0 device. Check BIOS NPU and amdxdna.")


def _xrt_failure(error: subprocess.CalledProcessError) -> str:
    """Explain XRT's locked device-heap allocation failure when limits confirm it."""
    import resource

    detail = (error.stderr or error.stdout or "").strip()
    allocation = re.search(r"mmap\(.*?len=(\d+).*?flags=(\d+).*?err=-11", detail)
    if allocation:
        length, flags = map(int, allocation.groups())
        map_locked = 0x2000  # Linux x86-64 MAP_LOCKED
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if flags & map_locked and soft != resource.RLIM_INFINITY and soft < length:
            limit = (
                "hard" if hard != resource.RLIM_INFINITY and hard < length else "soft"
            )
            return (
                f"XRT requested {length // 1024} KiB of locked memory, "
                f"but the session allows {soft // 1024} KiB. "
                f"Check ulimit -l and raise the {limit} memlock limit before "
                "launching NormCap. Retry xrt-smi examine."
            )
    return f"xrt-smi examine failed ({error.returncode}): {detail[-500:]}"


def _request_memlock() -> None:
    """Opt in only in a dedicated NPU process. The GUI must never call this."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft == resource.RLIM_INFINITY or soft >= XRT_MEMLOCK:
        return
    if hard == resource.RLIM_INFINITY or hard >= XRT_MEMLOCK:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (XRT_MEMLOCK, hard))
        return

    # Ask the local desktop agent to authorize only prlimit on this PID.
    # Never run Python or the OCR worker with elevated privileges.
    try:
        subprocess.run(  # noqa: S603
            [
                "/usr/bin/pkexec",
                "--disable-internal-agent",
                "/usr/bin/prlimit",
                "--pid",
                str(os.getpid()),
                f"--memlock={XRT_MEMLOCK}:{XRT_MEMLOCK}",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise AccelerationError(
            "Could not authorize a temporary 128 MiB XRT limit. "
            f"Check the desktop authentication agent. {detail.strip()}"
        ) from exc
    if resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] != XRT_MEMLOCK:
        raise AccelerationError("Temporary XRT memory limit did not take effect.")


def probe() -> str:
    address, device = device_info()
    if os.getenv("NORMCAP_XRT_MEMLOCK") == "1":
        _request_memlock()
    tool = shutil.which("xrt-smi") or "/opt/xilinx/xrt/bin/xrt-smi"
    try:
        report = subprocess.run(  # noqa: S603
            [tool, "examine", "--batch"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise AccelerationError(_xrt_failure(exc)) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise AccelerationError("Install XRT and check xrt-smi examine.") from exc
    versions = _xrt_versions(report, address)
    import onnxruntime as ort

    if PROVIDER not in ort.get_available_providers():
        raise AccelerationError(
            "Activate AMD's Ryzen AI Linux environment with the Vitis AI EP."
        )
    return f"{device}, ONNX Runtime {ort.__version__}, {versions}"


def _xrt_versions(report: str, address: str) -> str:
    """A driver version can be present even when the NPU table is empty."""
    if not any(
        address.lower() in line.lower() and "npu" in line.lower()
        for line in report.splitlines()
    ):
        raise AccelerationError(
            f"XRT did not list the NPU at {address}. Check xrt-smi examine."
        )
    versions = [
        line.strip()
        for line in report.splitlines()
        if line.strip().lower().startswith(("version", "amdxdna", "hash "))
    ]
    if not any(v.lower().startswith("version") for v in versions) or not any(
        v.lower().startswith("amdxdna") for v in versions
    ):
        raise AccelerationError(
            "Cannot identify XRT and amdxdna versions for safe cache reuse."
        )
    return ", ".join(versions)


def cache_root(hardware: str, runtime: str) -> Path:
    from normcap.detection.ocr.nemotron.models import REVISION

    root = os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache"
    stamp = hashlib.sha256(CONFIG.read_bytes())
    stamp.update(f"{REVISION}|{hardware}|{runtime}".encode())
    return Path(root) / "normcap/vitisai" / stamp.hexdigest()[:24]


def runtime_id() -> str:
    """Include the actual provider build even if ORT's version is unchanged."""
    import onnxruntime as ort

    capi = Path(ort.__file__).parent / "capi"
    libraries = sorted(capi.glob("*vitisai*.so*")) or sorted(capi.glob("*pybind*.so*"))
    if not libraries:
        raise AccelerationError(
            "Unable to fingerprint Vitis AI. Check AMD runtime installation."
        )
    digest = hashlib.sha256()
    for lib in libraries:
        with lib.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


if __name__ == "__main__":
    try:
        print(probe(), "(preflight only)")  # noqa: T201
    except (OSError, RuntimeError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
