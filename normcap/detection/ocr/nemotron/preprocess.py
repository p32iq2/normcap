"""Fit screen pixels to the detector without distorting the glyphs."""

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

SIZE = 1024
CONTENT = 960
OVERLAP = 224
NARROW = 240
DARK = 100


def starts(length: int, span: int) -> list[int]:
    if length <= span:
        return [0]
    steps = (length - span + span - OVERLAP - 1) // (span - OVERLAP)
    return [round(i * (length - span) / steps) for i in range(steps + 1)]


@dataclass(frozen=True)
class Tile:
    x: int
    y: int
    width: int
    height: int
    left: int
    top: int
    source_width: int
    source_height: int

    def restore(self, points: np.ndarray) -> np.ndarray:
        scale = (
            self.width / (SIZE - 2 * self.left),
            self.height / (SIZE - 2 * self.top),
        )
        return (points - (self.left, self.top)) * scale + (self.x, self.y)


def tiles(rgb: np.ndarray) -> Iterator[tuple[Tile, np.ndarray]]:
    height, width = rgb.shape[:2]
    if not width or not height:
        raise ValueError("Empty selection")
    # Give tiny text in narrow strips extra resolution, including long terminals.
    span = 640 if min(height, width) < NARROW else CONTENT
    for y in starts(height, span):
        for x in starts(width, span):
            crop = rgb[y : y + span, x : x + span]
            h, w = crop.shape[:2]
            scale = min(3, CONTENT / max(w, h))
            dw, dh = (max(2, 2 * round(n * scale / 2)) for n in (w, h))
            left, top = (SIZE - dw) // 2, (SIZE - dh) // 2
            if crop[::8, ::8].mean() < DARK:
                crop = 255 - crop
            resized = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(
                resized,
                top,
                top,
                left,
                left,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
            yield (
                Tile(x, y, w, h, left, top, width, height),
                np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
                / 255,
            )
