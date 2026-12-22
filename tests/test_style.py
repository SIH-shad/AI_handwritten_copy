import pytest
from PIL import Image

from hw.style import fit_word, load_style


def words(path, labels):
    for i in range(len(labels)):
        Image.new("RGB", (100, 64), "white").save(path / f"{i}.png")
    (path / "labels.tsv").write_text("".join(f"{i}.png\t{w}\n" for i, w in enumerate(labels)))


def test_fit_sizes():
    for size in [(50, 80), (900, 90)]:
        assert fit_word(Image.new("RGB", size, "white")).size == (256, 64)


def test_too_few_words(tmp_path):
    words(tmp_path, ["word"] * 3)
    with pytest.raises(ValueError, match="found 3"):
        load_style(str(tmp_path))


def test_style_shape_and_range(tmp_path):
    words(tmp_path, ["word"] * 6)
    s = load_style(str(tmp_path))
    assert tuple(s.shape) == (5, 3, 64, 256)
    assert s.min() >= -1 and s.max() <= 1
