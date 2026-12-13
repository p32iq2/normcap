import pytest

from normcap.detection.ocr.nemotron.layout import Word, layout, stitch

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")


@pytest.mark.parametrize(
    ("width", "height"), [(1, 301), (47, 3), (123, 245), (1401, 1000)]
)
def test_tiles(width, height):
    from normcap.detection.ocr.nemotron.preprocess import tiles

    rgb = np.full((height, width, 3), [220, 150, 110], dtype=np.uint8)
    seen = np.zeros((height, width), dtype=np.uint8)
    for tile, batch in tiles(rgb):
        assert batch.shape == (1, 3, 1024, 1024)
        assert batch.dtype == np.float32
        assert batch[0, :, 512, 512] == pytest.approx([220 / 255, 150 / 255, 110 / 255])
        x, y = tile.x, tile.y
        seen[y : y + tile.height, x : x + tile.width] += 1
        corners = tile.restore(
            np.array([[tile.left, tile.top], [1024 - tile.left, 1024 - tile.top]])
        )
        np.testing.assert_allclose(corners, [[x, y], [x + tile.width, y + tile.height]])
    assert seen.min() > 0
    if width > 960:
        assert seen.max() > 1


def test_layout():
    assert layout([]) == ""
    assert (
        layout(
            [
                Word(40, 20, 100, 34, "return", 0.9),
                Word(0, 0, 30, 14, "def", 0.8),
                Word(40, 0, 70, 14, "f()", 0.8),
                Word(71, 1, 78, 13, ":", 0.9),
                Word(40, 0, 58, 14, "f(", 0.3),
                Word(110, 21, 150, 33, "café", 0.8),
            ]
        )
        == "def f():\n    return café"
    )
    assert stitch("abcdabc", "abcdef", 3) == "abcdabcdef"


def test_fcos_and_rectification():
    pytest.importorskip("onnxruntime")
    from normcap.detection.ocr.nemotron.pipeline import rectify, regions

    conf = np.full((4, 4), -10, dtype=np.float32)
    conf[1, 1] = 5
    boxes = np.full((4, 4, 5), [4, 5, 4, 5, 0], dtype=np.float32)
    [(_, quad)] = regions(conf, boxes)
    np.testing.assert_allclose(quad, [[1, 2], [11, 2], [11, 10], [1, 10]])
    features = np.ones((8, 8, 128), np.float32)
    result = rectify(features, quad)
    assert result.shape == (1, 128, 8, 32)
    assert result[0, 0, 3, 4] == 1
    assert result[0, 0, 3, 15] == 0
