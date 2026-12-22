"""Write typed text in my handwriting."""
import argparse
from pathlib import Path

import torch

from hw.page import clean_text, make_page
from hw.style import load_style


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--text-file")
    p.add_argument("--out", default="out/page.png")
    p.add_argument("--words", default="data/words")
    p.add_argument("--weights", default="weights")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    text = a.text if a.text is not None else Path(a.text_file).read_text(encoding="utf-8")
    clean_text(text)  # fail before the slow model load
    style = load_style(a.words, a.seed)
    from hw.model import HandwritingModel

    model = HandwritingModel(a.weights, "cuda" if torch.cuda.is_available() else "cpu")
    failed: list[str] = []
    page = make_page(text, lambda word, seed: model.draw(word, style, seed), seed=a.seed, failed=failed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    page.save(a.out)
    print(f"Saved {a.out}")
    if failed:
        print("Left blank (try another --seed):", " ".join(failed))


if __name__ == "__main__":
    main()
