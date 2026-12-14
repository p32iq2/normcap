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
    monkeypatch.delenv("NORMCAP_XRT_MEMLOCK", raising=False)
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(hardware, "device_info", lambda: ("0000:c6:00.1", "XDNA 2"))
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


def test_xrt_strix_report():
    report = """
XRT
  Version              : 2.21.0
  Branch               : HEAD
  Hash                 : 00525e2c7c11c246553a029384342c94241e7ae5
  Hash Date            : 2025-12-06 00:12:39
  amdxdna              : 2.21.0_20251206, 2a023229318325ab1a4331693cf700048c938876
  NPU Firmware Version : 255.0.5.35

Device(s) Present
|BDF             |Name       |
|[0000:c6:00.1]  |NPU Strix  |
"""
    address = "0000:c6:00.1"
    versions = hardware._xrt_versions(report, address)
    assert "2.21.0_20251206" in versions
    assert "00525e2c" in versions
    with pytest.raises(hardware.AccelerationError, match="did not list"):
        hardware._xrt_versions(report, "0000:c7:00.1")
    with pytest.raises(hardware.AccelerationError, match="did not list"):
        hardware._xrt_versions(report.split("|[", maxsplit=1)[0], address)
    with pytest.raises(hardware.AccelerationError, match="versions"):
        hardware._xrt_versions(report.replace("amdxdna", "unknown"), address)


def test_no_memory_prompt_by_default(monkeypatch):
    monkeypatch.delenv("NORMCAP_XRT_MEMLOCK", raising=False)
    monkeypatch.setattr(hardware, "device_info", lambda: ("0000:c6:00.1", "XDNA 2"))
    monkeypatch.setattr(hardware, "_request_memlock", lambda: pytest.fail("Prompted"))
    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *args, **kwargs: hardware.subprocess.CompletedProcess([], 0, ""),
    )
    with pytest.raises(hardware.AccelerationError, match="did not list"):
        hardware.probe()


def test_memlock_scoped_to_current_process(monkeypatch):
    resource = pytest.importorskip("resource")
    original = 8 * 1024 * 1024
    target = 512 * 1024 * 1024
    limits = iter([(original, original), (target, target)])
    monkeypatch.setattr(resource, "getrlimit", lambda which: next(limits))
    calls = []
    monkeypatch.setattr(
        hardware.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd)
    )
    hardware._request_memlock()
    assert calls == [
        [
            "/usr/bin/pkexec",
            "--disable-internal-agent",
            "/usr/bin/prlimit",
            "--pid",
            str(hardware.os.getpid()),
            f"--memlock={target}:{target}",
        ]
    ]


def test_memlock_declined(monkeypatch):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(resource, "getrlimit", lambda which: (8388608, 8388608))

    def decline(cmd, **kwargs):
        raise hardware.subprocess.CalledProcessError(126, cmd, stderr="Cancelled")

    monkeypatch.setattr(hardware.subprocess, "run", decline)
    with pytest.raises(hardware.AccelerationError, match="Cancelled"):
        hardware._request_memlock()


@pytest.mark.parametrize("hard", [536870912, 1073741824, -1])
def test_soft_limit_only(monkeypatch, hard):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(resource, "getrlimit", lambda which: (8388608, hard))
    changes = []
    monkeypatch.setattr(resource, "setrlimit", lambda which, pair: changes.append(pair))
    hardware._request_memlock()
    assert changes == [(536870912, hard)]
