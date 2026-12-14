"""Additional fixed text/font cases defined before evaluating pipeline changes."""

from collections.abc import Iterator

from PIL import Image, ImageDraw, ImageFont
from PySide6 import QtGui


def cases() -> Iterator[tuple[str, QtGui.QImage, str]]:
    texts = [
        ("url", "https://example.org/releases/v2.4.1?lang=en&mode=local"),
        ("identifier", "loadConfigurationFromEnvironment_2026"),
        ("code", "if value != None:\n    print(value[0], 'done')"),
        ("punctuation", "Items: [0, 1, 2]; enabled=True"),
    ]
    styles = [
        ("mono-small", "DejaVuSansMono.ttf", 12, False),
        ("mono-dark", "DejaVuSansMono.ttf", 17, True),
        ("sans", "DejaVuSans.ttf", 14, False),
    ]
    for name, text in texts:
        for label, font, size, dark in styles:
            face = ImageFont.truetype(font, size)
            lines = text.splitlines()
            width = int(max(face.getlength(line) for line in lines)) + 30
            height = 2 * size * len(lines) + 12
            image = Image.new("RGB", (width, height), "black" if dark else "white")
            draw = ImageDraw.Draw(image)
            for i, line in enumerate(lines):
                draw.text(
                    (15, 5 + 2 * size * i),
                    line,
                    font=face,
                    fill="white" if dark else "black",
                )
            yield (
                name + "-" + label,
                QtGui.QImage(
                    image.tobytes(),
                    width,
                    height,
                    width * 3,
                    QtGui.QImage.Format.Format_RGB888,
                ).copy(),
                text,
            )
