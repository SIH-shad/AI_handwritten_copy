import numpy as np
import pytest
from PIL import Image, ImageDraw

from hw.page import X_HEIGHT, clean_text, make_page


def ink(word, seed):
    im = Image.new("L", (256, 64), 255)
    ImageDraw.Draw(im).rectangle([10, 20, 10 + 11 * len(word), 44], fill=0)
    return im


def test_quotes_replaced():
    assert clean_text("\u201chi\u201d \u2014 it\u2019s") == '"hi" - it\'s'


def test_bangla_rejected():
    with pytest.raises(ValueError, match="আ"):
        clean_text("আমি")


def test_long_word_rejected():
    with pytest.raises(ValueError, match="too long"):
        make_page("a" * 30, ink)


def test_blank_word_keeps_page_and_is_reported():
    failed = []
    blank = Image.new("L", (256, 64), 255)
    page = make_page("oh hello", lambda w, s: blank if w == "hello" else ink(w, s), failed=failed)
    assert failed == ["hello"] and np.array(page).min() < 100


def block(height):
    def draw(word, seed):
        im = Image.new("L", (256, 64), 255)
        ImageDraw.Draw(im).rectangle([10, 32 - height // 2, 10 + 11 * len(word), 32 + height // 2 - 1], fill=0)
        return im
    return draw


def ink_box(page):
    ys, xs = np.nonzero(np.array(page) < 128)
    return ys.min(), ys.max() + 1


def test_same_letter_size_whatever_the_model_scale():
    a = ink_box(make_page("on", block(60)))
    b = ink_box(make_page("on", block(30)))
    assert a == b and a[1] - a[0] == X_HEIGHT


def test_descender_goes_below_baseline():
    assert ink_box(make_page("gy", block(40)))[1] > ink_box(make_page("on", block(40)))[1]


def test_punctuation_drawn_separately_and_small():
    seen = []
    make_page('"today." 10:30 it\'s -', lambda w, s: (seen.append(w), ink(w, s))[1])
    assert seen == ['"', "today", ".", '"', "10:30", "it's", "-"]
    top, bottom = ink_box(make_page(".", block(40)))
    assert bottom - top < 8


def test_wraps_lines():
    page = make_page("word " * 30, ink)
    assert page.width == 900 and page.height > 100
