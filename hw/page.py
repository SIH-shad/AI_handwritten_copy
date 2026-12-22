"""Check the text and arrange drawn words into a page."""
from typing import Callable

import numpy as np
from PIL import Image

ALLOWED = set("!\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz ")
REPLACE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                         "\u2014": "-", "\u2026": "...", "\u00a0": " ", "\t": " ", "\r": ""})
MAX_WORD = 20


def clean_text(text: str) -> str:
    text = text.translate(REPLACE)
    bad = sorted(set(text) - ALLOWED - {"\n"})
    if bad:
        raise ValueError(f"The model cannot write these characters: {' '.join(bad)}")
    long = [w for w in text.split() if len(w) > MAX_WORD]
    if long:
        raise ValueError(f"Word too long (over {MAX_WORD} characters): {long[0]}")
    if not text.split():
        raise ValueError("There is no text to write.")
    return text


X_HEIGHT = 18  # pixels; every word is scaled to this letter size
BASELINE = 46  # below the top of a line
PUNCTUATION = "!\"#&'()*+,-./:;?"
# (top, bottom) of characters in x-heights above the baseline; other letters are (1, 0)
SHAPES = {
    **{c: (1.6, 0) for c in "bdfhklABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?#&"},
    "i": (1.5, 0), "t": (1.35, 0), "j": (1.5, -0.5), **{c: (1, -0.5) for c in "gpqy"},
    ".": (0.22, 0), ",": (0.22, -0.3), ":": (1, 0), ";": (1, -0.3), "-": (0.65, 0.45),
    "'": (1.6, 1.1), '"': (1.6, 1.1), "(": (1.6, -0.3), ")": (1.6, -0.3), "/": (1.6, 0),
    "*": (1.5, 0.8), "+": (1, 0.1),
}


def _pieces(token: str) -> list[str]:
    """Split punctuation off a word, as the model learnt them separately."""
    core = token.strip(PUNCTUATION)
    if not core:
        return list(token)
    start = token.index(core)
    return [*token[:start], core, *token[start + len(core):]]


def _draw_piece(word: str, seed: int, draw: Callable):
    """Return (image, top above baseline) at the common letter size, or None if blank."""
    top = max(SHAPES.get(c, (1, 0))[0] for c in word)
    bottom = min(SHAPES.get(c, (1, 0))[1] for c in word)
    for attempt in range(3):
        img = np.array(draw(word, seed + attempt * 100000).convert("L"))
        ys, xs = np.nonzero(img < 160)
        if len(xs):
            ink = Image.fromarray(img[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
            height = max(2, round((top - bottom) * X_HEIGHT))
            width = max(2, round(ink.width * height / ink.height))
            width = min(width, round(X_HEIGHT * 1.3 * len(word)))  # guard against a flat smear
            out = np.array(ink.resize((width, height), Image.LANCZOS))
            out[out > 215] = 255
            return out, round(top * X_HEIGHT)
    return None


def make_page(text: str, draw: Callable, width: int = 900, seed: int = 0,
              failed: list | None = None) -> Image.Image:
    """draw(word, seed) returns an image of the word. Blank words are added to `failed`."""
    text = clean_text(text)
    margin, gap, tight, line_h = 24, 14, 3, 72
    placed, x, y, index = [], margin, margin, 0
    for n, paragraph in enumerate(text.strip().split("\n")):
        if n:
            x, y = margin, y + line_h
        for token in paragraph.split():
            drawn = []
            for piece in _pieces(token):
                result = _draw_piece(piece, seed + index, draw)
                index += 1
                if result:
                    drawn.append(result)
                elif failed is not None:
                    failed.append(piece)
            total = sum(img.shape[1] for img, _ in drawn) + tight * max(0, len(drawn) - 1)
            if not drawn:
                total = X_HEIGHT * len(token)  # leave a space where the word should be
            if x > margin and x + total > width - margin:
                x, y = margin, y + line_h
            left = x
            for img, above in drawn:
                placed.append((img, left, y + BASELINE - above))
                left += img.shape[1] + tight
            x += total + gap
    page = Image.new("L", (width, y + line_h + margin), 255)
    for img, px, py in placed:
        mask = Image.fromarray(255 - img)
        page.paste(Image.fromarray(img), (px, py), mask)
    return page
