"""Asynchronous local OCR. Ending the worker frees ORT arenas and XRT handles."""

import json
import logging
import sys

from PySide6 import QtCore, QtGui

from normcap.detection.models import DetectionResult, TextDetector, TextType

logger = logging.getLogger(__name__)


def results(text: str, *, parse: bool) -> list[DetectionResult]:
    if not text:
        return []
    kind = TextType.MULTI_LINE if "\n" in text else TextType.SINGLE_LINE
    if parse and kind == TextType.SINGLE_LINE:
        if text.startswith(("https://", "http://")) and " " not in text:
            kind = TextType.URL
        elif text.count("@") == 1 and "." in text.split("@")[1] and " " not in text:
            kind = TextType.MAIL
    detector = TextDetector.OCR_PARSED if parse else TextDetector.OCR_RAW
    return [DetectionResult(text, kind, detector)]


class NeuralReader(QtCore.QObject):
    completed = QtCore.Signal(list)
    failed = QtCore.Signal(str)
    status = QtCore.Signal(str)

    def __init__(self, settings: QtCore.QSettings) -> None:
        super().__init__(settings)
        self.settings = settings
        self.worker: QtCore.QProcess | None = None
        self.pending = b""
        self.mode = ""
        self.idle = QtCore.QTimer(self, singleShot=True)
        self.idle.timeout.connect(self.release)
        self.deadline = QtCore.QTimer(self, singleShot=True)
        self.deadline.timeout.connect(lambda: self._failure("OCR worker timed out."))

    def start(self, image: QtGui.QImage) -> None:
        if self.pending:
            raise RuntimeError("OCR already running")
        self.idle.stop()
        rgb = image.convertToFormat(QtGui.QImage.Format.Format_RGB888)
        header = f"{rgb.width()} {rgb.height()} {rgb.bytesPerLine()}\n"
        self.pending = header.encode() + bytes(rgb.constBits())
        mode = self.settings.value("execution-mode", "auto")
        if self.worker:
            self._submit(self.mode)
            return
        if mode == "auto" and self.settings.value("cpu-fallback", True, type=bool):
            from normcap.detection.ocr.nemotron.hardware import device_info

            try:
                device_info()
            except (OSError, RuntimeError) as exc:
                logger.info("Automatic selection uses CPU: %s", exc)
                mode = "cpu"
        self._submit("cpu" if mode == "cpu" else "npu")

    def _submit(self, mode: str) -> None:
        if not self.worker:
            self.mode = mode
            process = QtCore.QProcess(self)
            process.setProcessChannelMode(
                QtCore.QProcess.ProcessChannelMode.ForwardedErrorChannel
            )
            process.readyReadStandardOutput.connect(self._receive)
            process.finished.connect(self._stopped)
            process.errorOccurred.connect(self._process_error)
            self.worker = process
            process.start(
                sys.executable, ["-m", "normcap.detection.ocr.nemotron.worker", mode]
            )
        self.deadline.start(30 * 60 * 1000)
        self.worker.write(self.pending)

    def _receive(self) -> None:
        if not self.worker or not self.worker.canReadLine():
            return
        try:
            data = json.loads(bytes(self.worker.readLine()))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._failure(
                "Invalid worker response. Check the installed NormCap version."
            )
            return
        if "error" in data:
            self._failure(data["error"])
            return
        self.deadline.stop()
        self.pending = b""
        self.status.emit(data["status"])
        self.retain()
        self.completed.emit(
            results(
                data["text"],
                parse=bool(self.settings.value("parse-text", True, type=bool)),
            )
        )

    def retain(self) -> None:
        self.idle.stop()
        policy = self.settings.value("model-retention", "timeout")
        if not self.settings.value("tray", False, type=bool) or policy == "release":
            self.release()
        elif policy == "timeout":
            self.idle.start(
                int(self.settings.value("model-timeout", 300, type=int)) * 1000
            )

    def _process_error(self, error: QtCore.QProcess.ProcessError) -> None:
        if self.worker and error != QtCore.QProcess.ProcessError.Crashed:
            self._failure(self.worker.errorString())

    def _stopped(self) -> None:
        if self.worker:
            self._failure(
                "The OCR process exited unexpectedly. Check the runtime logs."
            )

    def _failure(self, reason: str) -> None:
        message = f"Nemotron {self.mode.upper()}: {reason}"
        logger.warning("%s", message)
        pending = self.pending
        self.release()
        if not pending:
            self.status.emit(message)
            return
        if self.mode == "npu" and self.settings.value("cpu-fallback", True, type=bool):
            self.status.emit(f"{message} Retrying on CPU.")
            self.pending = pending
            self._submit("cpu")
        else:
            self.failed.emit(message)

    def release(self) -> None:
        self.idle.stop()
        self.deadline.stop()
        self.pending = b""
        process, self.worker = self.worker, None
        if process:
            process.blockSignals(True)
            process.closeWriteChannel()
            if not process.waitForFinished(300):
                process.kill()
                process.waitForFinished(1000)
            process.deleteLater()
