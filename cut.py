"""Cut page photos into labelled word images."""
import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from hw.segment import flatten, segment_words
from hw.style import fit_word


SKIP = "#skip"  # label for a junk or half-word crop


def check_sheet(out: Path, rows: list[tuple[str, str]]) -> None:
    """One picture showing every crop with its number and label."""
    cols, cell_w, cell_h = 4, 270, 90
    sheet = Image.new("RGB", (cols * cell_w, ((len(rows) + cols - 1) // cols) * cell_h), "#ddd")
    pen = ImageDraw.Draw(sheet)
    for i, (name, word) in enumerate(rows):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        sheet.paste(fit_word(Image.open(out / name)), (x + 7, y + 4))
        pen.text((x + 7, y + 72), f"{name}: {word}", fill="black")
    sheet.save(out / "check.png")


def relabel(rows: list[tuple[str, str]], words: list[str]) -> list[tuple[str, str]]:
    """Give the text's words to the crops in order; crops marked "#skip" are skipped."""
    left = iter(words)
    return [(name, SKIP if word == SKIP else next(left, "")) for name, word in rows]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photos", default="data/pages")
    p.add_argument("--text", default="data/text.txt")
    p.add_argument("--out", default="data/words")
    p.add_argument("--force", action="store_true", help="overwrite labels.tsv")
    p.add_argument("--relabel", action="store_true", help='redo labels, skipping crops marked "#skip"')
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.relabel:
        lines = (out / "labels.tsv").read_text(encoding="utf-8").splitlines()
        rows = [(n, w) for n, _, w in (line.partition("\t") for line in lines)]
        rows = relabel(rows, Path(a.text).read_text(encoding="utf-8").split())
        (out / "labels.tsv").write_text("".join(f"{n}\t{w}\n" for n, w in rows), encoding="utf-8")
        check_sheet(out, rows)
        print("Labels redone. Look at check.png again.")
        return
    if (out / "labels.tsv").exists() and not a.force:
        raise SystemExit(f"{out}/labels.tsv exists, maybe with your fixes. Use --force to redo it.")
    photos = sorted(f for f in Path(a.photos).iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not photos:
        raise SystemExit(f"No .jpg or .png photos in {a.photos}")
    words = Path(a.text).read_text(encoding="utf-8").split()

    rows = []
    for photo in photos:
        gray = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit(f"Cannot read {photo}")
        clean = flatten(gray)
        for x, y, w, h in segment_words(gray):
            name = f"{len(rows):04d}.png"
            cv2.imwrite(str(out / name), clean[y:y + h, x:x + w])
            rows.append((name, words[len(rows)] if len(rows) < len(words) else ""))
    if not rows:
        raise SystemExit("No words found. Check that the photos show dark writing on plain paper.")
    (out / "labels.tsv").write_text("".join(f"{n}\t{w}\n" for n, w in rows), encoding="utf-8")
    check_sheet(out, rows)
    print(f"Cut {len(rows)} words; the text has {len(words)}.")
    if len(rows) < 0.8 * len(words):
        print("WARNING: many words are missing. Retake the photos: unlined paper only, no hard shadow.")
    if len(rows) != len(words):
        print("The counts differ, so labels shift after the first mistake. Fix labels.tsv using check.png.")


if __name__ == "__main__":
    main()
