import os

import pytest

from normcap.detection.ocr.nemotron import deployment, hardware, models


@pytest.fixture
def prepare():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    from normcap.detection.ocr.nemotron import prepare

    return prepare


@pytest.mark.parametrize(
    ("mode", "context", "external", "error"),
    [
        (1, b"binary", False, ""),
        (0, b"file", False, "external context"),
        (1, b"", False, "No embedded"),
        (1, b"binary", True, "external weights"),
    ],
)
def test_context_storage(prepare, tmp_path, mode, context, external, error):
    onnx = pytest.importorskip("onnx")
    node = onnx.helper.make_node(
        "EPContext",
        ["input"],
        ["output"],
        domain="com.microsoft",
        embed_mode=mode,
        ep_cache_context=context,
    )
    graph = onnx.helper.make_graph([node], "sample", [], [])
    if external:
        tensor = graph.initializer.add()
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.external_data.add(key="location", value="original.data")
    path = tmp_path / "sample.onnx"
    path.write_bytes(onnx.helper.make_model(graph).SerializeToString())
    if error:
        with pytest.raises(hardware.AccelerationError, match=error):
            prepare.check_context(path)
    else:
        prepare.check_context(path)


def test_failed_smoke_cannot_publish(prepare, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("XLNX_ONNX_EP_REPORT_FILE", "previous")
    monkeypatch.setattr(hardware, "probe", lambda: "device")
    monkeypatch.setattr(hardware, "runtime_id", lambda: "provider")
    monkeypatch.setattr(models, "verify", lambda: tmp_path)
    (tmp_path / "charset.txt").write_bytes(b"test")
    steps = []

    def compile_pair(source, stage, cache, jobs):
        assert cache.is_dir()
        assert jobs == 2
        steps.extend((name, cache) for name in deployment.NETWORKS)

    def smoke(*, npu, staging=None):
        if not npu:
            steps.append(("cpu", None))
            return
        assert steps[-1][1].exists()
        assert staging.is_dir()
        raise hardware.AccelerationError("unverified")

    monkeypatch.setattr(prepare, "smoke", smoke)
    monkeypatch.setattr(prepare, "compile_pair", compile_pair)
    with pytest.raises(hardware.AccelerationError, match="unverified"):
        prepare.build(jobs=2)
    assert not list(tmp_path.rglob("current"))
    assert os.environ["XLNX_ONNX_EP_REPORT_FILE"] == "previous"
    assert [step[0] for step in steps] == ["cpu", *deployment.NETWORKS]


@pytest.mark.skipif(os.getenv("NORMCAP_TEST_MODELS") != "1", reason="Requires models")
def test_cpu_baseline(prepare):
    prepare.smoke(npu=False)


@pytest.mark.skipif(os.getenv("NORMCAP_TEST_NPU") != "1", reason="Requires deployment")
def test_deployed_pair_without_sources(prepare, monkeypatch):
    monkeypatch.setattr(models, "verify", lambda: pytest.fail("Used raw weights"))
    prepare.smoke(npu=True)


def test_network_cache_reuses_only_intact_completed_context(
    prepare, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prepare.os, "dup2", lambda *args: None)
    monkeypatch.setattr(prepare, "check_context", lambda path: None)
    source = tmp_path / "network.onnx"
    cache = tmp_path / "cache"
    calls = []

    def compile_network(source, stage, cache):
        assert not (stage / source.name).exists()
        calls.append(cache)
        (stage / source.name).write_bytes(b"embedded context")
        report = stage / source.stem / deployment.REPORT
        report.parent.mkdir(exist_ok=True)
        report.write_bytes(b"assignment")

    monkeypatch.setattr(prepare, "compile_network", compile_network)
    stage = prepare._cached_network(source, cache)
    assert len(calls) == 1
    assert prepare._cached_network(source, cache) == stage
    assert len(calls) == 1
    (stage / source.name).write_bytes(b"damaged")
    prepare._cached_network(source, cache)
    assert len(calls) == 2
    (stage / "sha256.json").unlink()
    prepare._cached_network(source, cache)
    assert len(calls) == 3
    (stage / "sha256.json").write_text("[]")
    prepare._cached_network(source, cache)
    assert len(calls) == 4


def test_failed_compilation_keeps_work_without_validating_context(
    prepare, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(prepare.os, "dup2", lambda *args: None)
    source = tmp_path / "network.onnx"
    cache = tmp_path / "cache"

    def fail(source, stage, cache):
        cache.mkdir()
        (cache / "compiler-work").write_bytes(b"expensive partial build")
        raise hardware.AccelerationError("runtime library missing")

    monkeypatch.setattr(prepare, "compile_network", fail)
    with pytest.raises(hardware.AccelerationError, match="library missing"):
        prepare._cached_network(source, cache)
    work = cache / source.stem
    assert (work / "compiler/compiler-work").is_file()
    assert not (work / "context/sha256.json").exists()


def test_missing_build_dependency_does_not_start_inference(prepare, monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(prepare.importlib, "import_module", missing)
    monkeypatch.setattr(prepare, "smoke", lambda **kwargs: pytest.fail("Started OCR"))
    with pytest.raises(hardware.AccelerationError, match="build environment"):
        prepare.build()
