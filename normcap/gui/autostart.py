"""Manage only NormCap's own per-user Linux autostart entry."""

import os
import sys
from pathlib import Path

from PySide6 import QtCore


def sync(settings: QtCore.QSettings) -> None:
    if sys.platform != "linux":
        return
    root = os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config"
    path = Path(root) / "autostart/com.github.dynobo.normcap-background.desktop"
    if not settings.value("tray", False, type=bool) and settings.value(
        "start-at-login", False, type=bool
    ):
        settings.setValue("start-at-login", False)
    if not settings.value("start-at-login", False, type=bool):
        path.unlink(missing_ok=True)
        return

    # Escape both Desktop Entry string and quoted Exec argument metacharacters.
    executable = Path(sys.executable)
    launcher = executable.with_name("normcap-ryzenai-python")
    if sys.prefix != sys.base_prefix and os.access(launcher, os.X_OK):
        executable = launcher
    python = str(executable).replace("\\", "\\\\\\\\").replace("%", "%%")
    for char in ('"', "$", "`"):
        python = python.replace(char, "\\\\" + char)
    entry = (
        "[Desktop Entry]\nType=Application\nName=NormCap\n"
        f'Exec="{python}" -m normcap --background-mode\n'
        "Terminal=false\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    file = QtCore.QSaveFile(str(path))
    if not file.open(QtCore.QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    if file.write(entry.encode()) != len(entry.encode()) or not file.commit():
        raise OSError(file.errorString())
