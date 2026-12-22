"""Choose my word images and prepare them as the style input."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SIZE = (256, 64)
N_STYLE = 5


def fit_word(img: Image.Image) -> Image.Image:
    """Resize to height 64 (less if too wide) and centre on a white 256x64 image."""
    img = img.convert("RGB")
    scale = min(SIZE[1] / img.height, SIZE[0] / img.width)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))))
    out = Image.new("RGB", SIZE, "white")
    out.paste(img, ((SIZE[0] - img.width) // 2, (SIZE[1] - img.height) // 2))
    return out


def load_style(words_dir: str, seed: int = 0) -> torch.Tensor:
    """Return 5 of my words as a (5, 3, 64, 256) tensor in [-1, 1]."""
    folder = Path(words_dir)
    usable = []
    for line in (folder / "labels.tsv").read_text(encoding="utf-8").splitlines():
        name, _, word = line.partition("\t")
        if len(word.strip()) >= 4 and word.strip() != "#skip" and (folder / name).exists():
            usable.append(folder / name)
    if len(usable) < N_STYLE:
        raise ValueError(f"Need {N_STYLE} words of 4+ letters in {words_dir}, found {len(usable)}.")
    picked = random.Random(seed).sample(usable, N_STYLE)
    arrays = [np.asarray(fit_word(Image.open(p)), dtype=np.float32) for p in picked]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2) / 127.5 - 1.0
