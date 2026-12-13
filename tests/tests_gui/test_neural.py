import os
import sys

import pytest
from PySide6 import QtGui

from normcap import clipboard
from normcap.detection import detector
from normcap.detection.models import DetectionMode, TextType
from normcap.gui import autostart, neural


@pytest.mark.skipif(sys.platform != "linux", reason="XDG autostart")
def test_login_requires_background(tmp_path, temp_settings, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    autostart.sync(temp_settings)
    assert not (tmp_path / "autostart").exists()
    temp_settings.setValue("tray", True)
    temp_settings.setValue("start-at-login", True)
    autostart.sync(temp_settings)
    [path] = (tmp_path / "autostart").glob("*.desktop")
    assert " -m normcap --background-mode" in path.read_text()
    temp_settings.setValue("tray", False)
    autostart.sync(temp_settings)
    assert not path.exists()
    assert not temp_settings.value("start-at-login", type=bool)


@pytest.mark.skipif(sys.platform != "linux", reason="Native Linux menu")
def test_choose_neural(menu_btn):
    menu_btn.menu().aboutToShow.emit()
    assert not menu_btn.findChild(QtGui.QAction, "start-at-login").isEnabled()
    menu_btn.findChild(QtGui.QAction, "ocr-engine-nemotron").trigger()
    assert menu_btn.settings.value("ocr-engine") == "nemotron"
    menu_btn.findChild(QtGui.QAction, "execution-mode-cpu").trigger()
    assert menu_btn.settings.value("execution-mode") == "cpu"


def test_codes_first(monkeypatch):
    image = QtGui.QImage(5, 5, QtGui.QImage.Format.Format_RGB32)
    started = []

    def detect():
        return detector.detect(
            image,
            None,
            None,
            "eng",
            detect_mode=DetectionMode.CODES | DetectionMode.TEXT,
            parse_text=True,
            start_ocr=started.append,
        )

    result = neural.results("sample", parse=False)
    monkeypatch.setattr(detector.codes.detector, "detect_codes", lambda image: result)
    assert detect() == result
    assert not started
    monkeypatch.setattr(detector.codes.detector, "detect_codes", lambda image: [])
    assert detect() is None
    assert started == [image]


def test_persistent_clipboard(monkeypatch):
    handlers = [clipboard.Handler.QT, clipboard.Handler.XCLIP]
    calls = []
    monkeypatch.setattr(clipboard.main, "get_available_handlers", lambda: handlers)
    monkeypatch.setattr(
        clipboard.main, "_copy", lambda text, handler: calls.append(handler) is None
    )
    assert clipboard.copy("test", persistent=True)
    assert calls == [clipboard.Handler.XCLIP]


@pytest.mark.parametrize("fallback", [True, False])
def test_failure_retries_once(temp_settings, monkeypatch, fallback):
    temp_settings.setValue("cpu-fallback", fallback)
    reader = neural.NeuralReader(temp_settings)
    reader.mode = "npu"
    reader.pending = b"input"
    attempts = []
    errors = []
    reader.failed.connect(errors.append)
    monkeypatch.setattr(reader, "_submit", attempts.append)
    reader._failure("No NPU")
    if fallback:
        assert attempts == ["cpu"]
        assert reader.pending
        reader.mode = "cpu"
        reader._failure("No models")
    else:
        assert not attempts
    assert len(errors) == 1
    assert not reader.pending


def test_retention(temp_settings, qtbot):
    reader = neural.NeuralReader(temp_settings)
    assert reader.worker is None
    temp_settings.setValue("tray", True)
    temp_settings.setValue("model-retention", "timeout")
    temp_settings.setValue("model-timeout", 30)
    reader.retain()
    assert reader.idle.interval() == 30000
    assert reader.idle.isActive()
    temp_settings.setValue("model-retention", "keep")
    reader.retain()
    assert not reader.idle.isActive()
    reader.pending = b"test"
    temp_settings.setValue("tray", False)
    reader.retain()
    assert not reader.pending


@pytest.mark.skipif(
    os.getenv("NORMCAP_TEST_MODELS") != "1", reason="Requires verified Nemotron models"
)
def test_real_worker(qtbot, temp_settings):
    from tests.benchmark_ocr import cases

    temp_settings.setValue("execution-mode", "cpu")
    temp_settings.setValue("tray", True)
    temp_settings.setValue("model-retention", "timeout")
    reader = neural.NeuralReader(temp_settings)
    _, image, text = next(cases())
    try:
        for _ in range(2):
            previous = reader.worker
            with qtbot.waitSignal(reader.completed, timeout=60000) as signal:
                reader.start(image)
            assert signal.args[0][0].text == text
            assert signal.args[0][0].text_type == TextType.MULTI_LINE
            assert reader.worker is not None
            if previous:
                assert previous is reader.worker
        reader.idle.start(10)
        qtbot.waitUntil(lambda: reader.worker is None, timeout=3000)
        assert not reader.pending
        assert not reader.idle.isActive()
    finally:
        reader.release()


def test_missing_models_leave_no_worker(qtbot, temp_settings, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    temp_settings.setValue("execution-mode", "cpu")
    reader = neural.NeuralReader(temp_settings)
    image = QtGui.QImage(7, 13, QtGui.QImage.Format.Format_RGB32)
    image.fill("white")
    with qtbot.waitSignal(reader.failed, timeout=10000) as failure:
        reader.start(image)
    assert "--install" in failure.args[0]
    assert reader.worker is None
    assert not reader.pending
    assert not any(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform != "linux", reason="XDG autostart")
def test_login_uses_runtime_launcher(tmp_path, temp_settings, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    launcher = tmp_path / "normcap-ryzenai-python"
    launcher.touch(mode=0o700)
    temp_settings.setValue("tray", True)
    temp_settings.setValue("start-at-login", True)
    autostart.sync(temp_settings)
    [path] = (tmp_path / "autostart").glob("*.desktop")
    assert f'Exec="{launcher}" -m normcap --background-mode' in path.read_text()
