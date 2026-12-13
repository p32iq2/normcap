import os

import pytest
from PySide6 import QtCore, QtGui

from normcap.gui import application
from normcap.gui.settings import Settings


@pytest.mark.gui
@pytest.mark.skipif(
    os.getenv("NORMCAP_TEST_MODELS") != "1", reason="Requires verified Nemotron models"
)
def test_crop_and_release(qapp, qtbot, monkeypatch, select_region):
    from tests.benchmark_ocr import cases

    _, image, expected = next(cases())
    settings = Settings(
        organization="normcap_test_neural",
        init_settings={
            "ocr-engine": "nemotron",
            "execution-mode": "cpu",
            "tray": False,
            "notification": False,
            "has-screenshot-permission": True,
            "model-retention": "keep",
            "detect-codes": True,
        },
    )
    monkeypatch.setattr(qapp, "settings", settings)
    monkeypatch.setattr(qapp.reader, "settings", settings)
    canvas = QtGui.QImage(qapp.primaryScreen().size(), QtGui.QImage.Format.Format_RGB32)
    canvas.fill("white")
    with QtGui.QPainter(canvas) as painter:
        painter.drawImage(32, 64, image)
    monkeypatch.setattr(application.screenshot, "capture", lambda: [canvas])
    received = []
    monkeypatch.setattr(
        application.clipboard,
        "copy",
        lambda text, persistent: received.append((text, persistent)) is None,
    )
    try:
        qapp._show_windows(delay_screenshot=False)
        assert qapp.reader.worker is None
        start = QtCore.QPoint(32, 64)
        end = start + QtCore.QPoint(image.width() - 1, image.height() - 1)
        with qtbot.waitSignal(qapp.com.on_exit_application, timeout=60000):
            select_region(qapp.windows[0], (start, end))
        assert received == [(expected, True)]
        assert qapp.reader.worker is None
        assert not qapp.windows
        assert not qapp.processing
        assert all(screen.screenshot.isNull() for screen in qapp.display_screens)
    finally:
        qapp.reader.release()
        settings.clear()
