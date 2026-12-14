"""Nemotron word detection and recognition using AMD's static English exports."""

import json
import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from normcap.detection.ocr.nemotron import deployment, hardware, models
from normcap.detection.ocr.nemotron.inference import Network
from normcap.detection.ocr.nemotron.layout import Word, layout, stitch
from normcap.detection.ocr.nemotron.preprocess import SIZE, Tile, tiles

PEAK_THRESHOLD = 0.45
MIN_SPLIT_HEIGHT = 4
MAX_ASPECT = 11
EDGE_MARGIN = 5


def regions(
    confidence: np.ndarray, boxes: np.ndarray, *, confidence_ranking: bool = False
) -> Iterator[tuple[float, np.ndarray]]:
    """Select FCOS peaks, then undo stride and rotated edge distances."""
    top, right, bottom, left, _ = boxes.transpose(2, 0, 1)
    horizontal = np.minimum(left, right) / np.maximum(1, np.maximum(left, right))
    vertical = np.minimum(top, bottom) / np.maximum(1, np.maximum(top, bottom))
    center = np.sqrt(np.maximum(0, horizontal * vertical))
    normalizer = 1 + np.exp(-confidence.clip(-50, 50))
    probabilities = 1 / normalizer
    scores = center * probabilities if confidence_ranking else center / normalizer
    peaks = (scores > PEAK_THRESHOLD) & (
        scores == cv2.dilate(scores, np.ones((3, 3), np.uint8))
    )
    quads, bounds, weights = [], [], []
    for y, x in zip(*np.nonzero(peaks), strict=True):
        t, r, b, distance, angle = boxes[y, x]
        u = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        v = np.array([-u[1], u[0]], dtype=np.float32)
        origin = np.array([x * 4 + 2, y * 4 + 2], dtype=np.float32)
        quad = origin + np.array(
            [-distance * u - t * v, r * u - t * v, r * u + b * v, -distance * u + b * v]
        )
        quads.append(quad)
        bounds.append(cv2.boundingRect(quad))
        # BF16 peaks need confidence ranking as in NVIDIA's reference. Keep
        # the established FP32 ranking, which passed separate validation.
        weights.append(
            float(probabilities[y, x] if confidence_ranking else scores[y, x])
        )
    for idx in cv2.dnn.NMSBoxes(bounds, weights, 0.0, 0.5):
        yield weights[idx], quads[idx]


def rectify(features: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Sample detector features at pixel centers as in NVIDIA QuadRectify."""
    origin, end, _, base = quad
    u, v = end - origin, base - origin
    width = min(
        32, max(2, math.ceil(8 * np.linalg.norm(u) / max(2, np.linalg.norm(v))))
    )
    rows, cols = np.mgrid[:8, :width].astype(np.float32)
    grid = (
        origin + (cols[..., None] + 0.5) * u / width + (rows[..., None] + 0.5) * v / 8
    ) / 4 - 0.5
    result = np.zeros((1, 128, 8, 32), dtype=np.float32)
    samples = cv2.remap(features, grid, None, cv2.INTER_LINEAR)
    result[0, :, :, :width] = samples.transpose(2, 0, 1)
    return result


def separate(
    data: np.ndarray, quads: list[np.ndarray]
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Introduce gutters in long horizontal runs before extracting features.

    A word longer than the decoder can represent can produce several conflicting
    boxes. Split near low-ink columns, keeping the original coordinate system.
    """
    runs = []
    for x, y, w, h in sorted(map(cv2.boundingRect, quads), key=lambda box: box[0]):
        if h < MIN_SPLIT_HEIGHT or w < 6 * h or w > SIZE:
            continue
        for run in runs:
            if run[1] > x and abs(run[2] - y) < h / 2:
                run[1] = max(run[1], x + w)
                break
        else:
            runs.append([max(0, x), x + w, y, h])
    result = data
    gutters = []
    for x0, x1, y, h in runs:
        if x1 - x0 < 10 * h:
            continue
        if result is data:
            result = data.copy()
        y0, y1 = max(0, y - 2), min(SIZE, y + h + 2)
        region = result[0, :, y0:y1, x0:x1].transpose(1, 2, 0)
        if not region.size:
            continue
        bg = np.median(region[[0, -1]], axis=(0, 1))
        ink = np.abs(region - bg).mean(axis=(0, 2))
        start = 0
        while len(ink) - start > 6 * h:
            low = start + 3 * h
            stop = low + int(ink[low : low + 2 * h].argmin())
            gutter = max(2, h // 5)
            a, b = stop - h, stop + h
            region[:, a : stop - gutter] = cv2.resize(
                region[:, a:stop], (h - gutter, y1 - y0)
            )
            region[:, stop + gutter : b] = cv2.resize(
                region[:, stop:b], (h - gutter, y1 - y0)
            )
            region[:, stop - gutter : stop + gutter] = bg
            gutters.append((x0 + stop, y0, y1, gutter))
            start = stop
    return result, gutters


class Pipeline:
    def __init__(self, *, npu: bool = False, staging: Path | None = None) -> None:
        self._confidence_ranking = npu
        if npu:
            cache = hardware.cache_root(hardware.probe(), hardware.runtime_id())
            root = staging or deployment.resolve(cache)
        else:
            root = models.verify()
            cache = None
        self.chars = [
            "",
            "",
            "�",
            *json.loads((root / "charset.txt").read_text(encoding="utf8")),
        ]
        self.detector = Network(root / (models.DETECTOR + ".onnx"), cache)
        self.recognizer = Network(root / (models.RECOGNIZER + ".onnx"), cache)

    def _recognize(self, features: np.ndarray, quad: np.ndarray) -> str:
        data = rectify(features, quad)
        logits = self.recognizer.run(data)[0][0]
        ids = logits.argmax(axis=1).tolist()
        if 1 in ids:
            ids = ids[: ids.index(1)]
        return "".join(self.chars[i] for i in ids).strip()

    def _read(self, features: np.ndarray, quad: np.ndarray) -> str:
        u = quad[1] - quad[0]
        ratio = np.linalg.norm(u) / max(1, np.linalg.norm(quad[3] - quad[0]))
        if ratio <= MAX_ASPECT:
            return self._recognize(features, quad)
        # The recognizer has only 32 positions. Overlap adjacent windows by 25%.
        count = math.ceil((ratio - 2) / 7)
        result = ""
        for i in range(count):
            start = i / (count + 1 / 3)
            end = (i + 4 / 3) / (count + 1 / 3)
            part = quad.copy()
            part[[0, 3]] += start * u
            part[[1, 2]] -= (1 - end) * u
            text = self._recognize(features, part)
            result = stitch(result, text, round(len(text) / 4)) if result else text
        return result

    def _words(self, tile: Tile, data: np.ndarray) -> Iterator[Word]:
        confidence, boxes, output = self.detector.run(data)
        candidates = list(
            regions(
                confidence[0], boxes[0], confidence_ranking=self._confidence_ranking
            )
        )
        split, gutters = separate(data, [quad for _, quad in candidates])
        if gutters:
            confidence, boxes, output = self.detector.run(split)
            candidates = list(
                regions(
                    confidence[0], boxes[0], confidence_ranking=self._confidence_ranking
                )
            )
        features = np.ascontiguousarray(output[0].transpose(1, 2, 0))
        for score, quad in candidates:
            original = quad.copy()
            for x, y0, y1, gutter in gutters:
                if y0 <= quad[:, 1].mean() <= y1:
                    near = np.abs(quad[:, 0] - x) < 2 * gutter + 3
                    original[near, 0] = x
            points = tile.restore(original)
            left, top = points.min(axis=0)
            right, bottom = points.max(axis=0)
            cx, cy = points.mean(axis=0) - (tile.x, tile.y)
            if not (0 <= cx < tile.width and 0 <= cy < tile.height):
                continue
            margin = min(
                left - tile.x if tile.x else EDGE_MARGIN,
                top - tile.y if tile.y else EDGE_MARGIN,
                tile.x + tile.width - right
                if tile.x + tile.width < tile.source_width
                else EDGE_MARGIN,
                tile.y + tile.height - bottom
                if tile.y + tile.height < tile.source_height
                else EDGE_MARGIN,
            )
            if text := self._read(features, quad):
                yield Word(
                    left,
                    top,
                    right,
                    bottom,
                    text,
                    score - (0.5 if margin < EDGE_MARGIN else 0),
                )

    def read(self, rgb: np.ndarray) -> str:
        return layout(
            [word for tile, data in tiles(rgb) for word in self._words(tile, data)]
        )
