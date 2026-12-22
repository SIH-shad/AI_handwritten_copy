"""Make a single HTML page that writes typed text with your own letters."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from hw.letters import LAYOUTS, character_boxes
from hw.page import SHAPES

X = 40  # x-height of stored letters, in pixels
SMALL = set("acemnorsuvwxz")


def glyph(clean, box, unit):
    ch, x, y, w, h, baseline = box
    if ch in ".,:;'\"":
        unit *= 1.3  # small marks photograph heavy, so shrink them a little
    if ch in "!?":
        unit *= 1.15  # these come out taller than in running handwriting
    ink = 255.0 - clean[y:y + h, x:x + w]
    strong = max(np.percentile(ink[ink > 20], 90), 60)
    alpha = np.clip(ink * 340 / strong, 0, 255).astype(np.uint8)
    size = (max(1, round(w * X / unit)), max(1, round(h * X / unit)))
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    rgba = np.dstack([np.full_like(alpha, 40)] * 3 + [alpha])
    png = base64.b64encode(cv2.imencode(".png", rgba)[1]).decode()
    if ch.isalnum():  # keep exactly where you wrote it on the line
        below = (y + h - baseline) * X / unit
    else:
        below = -SHAPES.get(ch, (1, 0))[1] * X
    return ch, {"src": "data:image/png;base64," + png, "w": size[0], "h": size[1], "below": round(float(below), 1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--letters1", required=True, help="upright photo: a-z once, then A-Z")
    p.add_argument("--letters2", required=True, help="upright photo: a-z twice")
    p.add_argument("--digits", required=True, help="upright photo: digits and punctuation")
    p.add_argument("--out", default="out/my_handwriting.html")
    a = p.parse_args()

    pages = {}
    for key, path in [("letters1", a.letters1), ("letters2", a.letters2), ("digits", a.digits)]:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"Cannot read {path}")
        pages[key] = character_boxes(gray, LAYOUTS[key])

    def median_height(key, wanted):
        return float(np.median([b[4] for b in pages[key][1] if b[0] in wanted]))

    units = {k: median_height(k, SMALL) for k in ("letters1", "letters2")}
    cap_ratio = median_height("letters1", set("ABCDEFHIKLMNOPRSTUVWXZ")) / units["letters1"]
    units["digits"] = median_height("digits", set("0123456789")) / cap_ratio

    glyphs: dict[str, list] = {}
    for key, (clean, boxes) in pages.items():
        for box in boxes:
            ch, g = glyph(clean, box, units[key])
            glyphs.setdefault(ch, []).append(g)

    template = Path(__file__).with_name("letters_page.html").read_text(encoding="utf-8")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(template.replace("__GLYPHS__", json.dumps(glyphs)).replace("__X__", str(X)),
                           encoding="utf-8")
    print(f"Saved {a.out} with {sum(map(len, glyphs.values()))} characters")


if __name__ == "__main__":
    main()
