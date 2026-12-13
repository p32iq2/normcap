import json

import pytest

from normcap.detection.ocr.nemotron import hardware


def test_cache_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    first = hardware.cache_root("driver", "runtime")
    assert first.is_relative_to(tmp_path)
    assert hardware.cache_root("driver", "runtime") == first
    assert hardware.cache_root("new", "runtime") != first
    assert hardware.cache_root("driver", "new") != first


@pytest.mark.parametrize(
    ("assigned", "executed"), [(True, False), (False, True), (True, True)]
)
def test_requires_both_report_and_profile(tmp_path, assigned, executed):
    pytest.importorskip("onnxruntime")
    from normcap.detection.ocr.nemotron.inference import check_execution

    report = tmp_path / "report.json"
    profile = tmp_path / "profile.json"
    report.write_text(
        json.dumps({"deviceStat": [{"name": "DPU", "nodeNum": int(assigned)}]})
    )
    provider = hardware.PROVIDER if executed else "CPUExecutionProvider"
    profile.write_text(
        json.dumps(
            [
                {
                    "cat": "Node",
                    "name": "fused_kernel_time",
                    "args": {"provider": provider},
                    "dur": 15,
                }
            ]
        )
    )
    if assigned and executed:
        assert "1 NPU" in check_execution(report, profile)
    else:
        with pytest.raises(hardware.AccelerationError):
            check_execution(report, profile)


def test_no_accelerator(tmp_path, monkeypatch):
    monkeypatch.setattr(hardware, "SYSFS", tmp_path)
    with pytest.raises(hardware.AccelerationError, match="amdxdna"):
        hardware.probe()


@pytest.mark.parametrize(
    ("limit", "expected"), [(8388608, "hard memlock"), (134217728, "soft memlock")]
)
def test_xrt_memory_limit(monkeypatch, limit, expected):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(hardware, "device_info", lambda: "XDNA 2")
    monkeypatch.setattr(resource, "getrlimit", lambda which: (8388608, limit))

    def examine(*args, **kwargs):
        raise hardware.subprocess.CalledProcessError(
            1,
            "xrt-smi",
            stderr="mmap(addr=0x0, len=67108864, prot=3, flags=8209, "
            "offset=4294967296) failed (err=-11)",
        )

    monkeypatch.setattr(hardware.subprocess, "run", examine)
    with pytest.raises(hardware.AccelerationError, match=expected):
        hardware.probe()


def test_preserve_unrelated_xrt_failure():
    pytest.importorskip("resource")
    error = hardware.subprocess.CalledProcessError(
        1, "xrt-smi", stderr="firmware mismatch"
    )
    assert "firmware mismatch" in hardware._xrt_failure(error)
