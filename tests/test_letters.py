import cv2
import numpy as np
import pytest

from hw.letters import character_boxes


def page():
    img = np.full((400, 900), 255, np.uint8)
    for row, text in enumerate(["abci", "xyz"]):
        for i, ch in enumerate(text):
            cv2.putText(img, ch, (100 + 150 * i, 120 + 170 * row), 0, 2, 0, 4)
    return img


def test_each_character_is_one_box_with_a_baseline():
    _, boxes = character_boxes(page(), ["abci", "xyz"])
    assert [b[0] for b in boxes] == list("abcixyz")
    assert abs(boxes[0][5] - 120) < 6 and boxes[5][2] + boxes[5][4] > boxes[5][5] + 8  # y hangs below


def test_wrong_count_is_reported():
    with pytest.raises(ValueError, match="found 7"):
        character_boxes(page(), ["abc"])


def test_letters_sit_on_one_straight_line():
    from build_letters_page import X, place

    assert place("a", 20, 37) == (round(20 * X / 37), X, 0)  # same height, on the line
    assert place("b", 20, 60)[2] == 0 and place("H", 30, 70)[2] == 0
    w, h, below = place("y", 30, 70, unit=37)
    assert below == h - X > 0  # top lines up with other letters, tail hangs below
