"""Reconstruct horizontal screen text from overlapping word hypotheses."""

from dataclasses import dataclass
from statistics import median

MIN_INDENT = 2
MIN_PITCH_SAMPLE = 3


@dataclass(frozen=True)
class Word:
    left: float
    top: float
    right: float
    bottom: float
    text: str
    score: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2


def duplicates(a: Word, b: Word) -> bool:
    dx = min(a.right, b.right) - max(a.left, b.left)
    dy = min(a.bottom, b.bottom) - max(a.top, b.top)
    return dx > 0.65 * min(a.width, b.width) and dy > 0.55 * min(a.height, b.height)


def stitch(left: str, right: str, overlap: int) -> str:
    """Resolve repeated substrings using expected overlap in characters."""
    limit = min(len(left), len(right), overlap + 3)
    matches = [n for n in range(2, limit + 1) if left.endswith(right[:n])]
    if matches:
        return left + right[min(matches, key=lambda n: abs(n - overlap)) :]
    return left[: len(left) - overlap // 2] + right[overlap - overlap // 2 :]


def _line(words: list[Word], origin: float, pitch: float) -> str:
    words.sort(key=lambda w: w.left)
    previous = words[0]
    indent = round((previous.left - origin) / pitch)
    text = " " * (indent if indent >= MIN_INDENT else 0) + previous.text
    for word in words[1:]:
        gap = word.left - previous.right
        if gap < -1.5 * pitch:
            text = stitch(text, word.text, round(-gap / pitch))
        else:
            adjacent = (
                word.text.startswith(tuple(".,:;!?)({]}["))
                or previous.text.endswith(("(", "[", "{"))
                or previous.text == "."
            )
            spaces = (
                int(gap > (0.65 if adjacent else 0.18) * pitch)
                if gap < 1.8 * pitch
                else round(gap / pitch)
            )
            text += " " * spaces + word.text
        previous = word
    return text


def layout(words: list[Word]) -> str:
    kept: list[Word] = []
    for word in sorted(words, key=lambda w: -w.score):
        if not any(duplicates(word, other) for other in kept):
            kept.append(word)
    if not kept:
        return ""
    lines: list[list[Word]] = []
    for word in sorted(kept, key=lambda w: w.middle):
        if (
            not lines
            or abs(word.middle - lines[-1][0].middle)
            > max(word.height, lines[-1][0].height) * 0.65
        ):
            lines.append([])
        lines[-1].append(word)
    pitch = median(
        [w.width / len(w.text) for w in kept if len(w.text) >= MIN_PITCH_SAMPLE]
        or [w.height * 0.65 for w in kept]
    )
    origin = min(w.left for w in kept)
    return "\n".join(_line(line, origin, max(1, pitch)) for line in lines)
