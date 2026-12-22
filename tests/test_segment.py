import cv2
import numpy as np

from hw.segment import flatten, segment_words


def page(shadow=False, scale=1):
    img = np.full((400 * scale, 800 * scale), 255, np.uint8)
    for word, (x, y) in [("hello", (40, 100)), ("there", (400, 100)), ("friend", (40, 250))]:
        cv2.putText(img, word, (x * scale, y * scale), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2 * scale, 0, 3 * scale)
    if shadow:
        img = (img * np.linspace(1.0, 0.45, img.shape[1])).astype(np.uint8)
    return img


def test_three_words_in_reading_order():
    b = segment_words(page())
    assert len(b) == 3
    assert b[0][0] < b[1][0] and b[2][1] > b[0][1]


def test_shadow():
    assert len(segment_words(page(shadow=True))) == 3


def test_large_photo():
    assert len(segment_words(page(scale=4))) == 3


def test_flatten_makes_paper_white():
    assert np.median(flatten(page(shadow=True))) == 255


def test_desk_around_paper():
    img = page()
    framed = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=60)
    assert len(segment_words(framed)) == 3


def test_sharp_shadow_edge():
    img = page().astype(float)
    img[:, 370:] *= 0.45
    assert len(segment_words(img.astype(np.uint8))) == 3


def test_letters_written_apart_stay_one_word():
    img = np.full((300, 900), 255, np.uint8)
    for start, word in [(40, "lazy"), (500, "pencils")]:
        x = start
        for letter in word:
            cv2.putText(img, letter, (x, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
            x += cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3)[0][0] + 6
    assert len(segment_words(img)) == 2


def test_paper_edge_line_is_not_a_word():
    img = page()
    cv2.line(img, (700, 230), (700, 270), 0, 1)
    assert len(segment_words(img)) == 3
