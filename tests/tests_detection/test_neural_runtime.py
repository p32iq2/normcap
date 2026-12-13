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
