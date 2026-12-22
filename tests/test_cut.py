from cut import relabel


def test_skipped_crops_do_not_use_a_word():
    rows = [("0.png", "one"), ("1.png", "#skip"), ("2.png", "two")]
    assert relabel(rows, ["one", "two"]) == [("0.png", "one"), ("1.png", "#skip"), ("2.png", "two")]
    shifted = [("0.png", "one"), ("1.png", "#skip"), ("2.png", "three")]
    assert relabel(shifted, ["one", "two", "three"])[2] == ("2.png", "two")


def test_a_real_dash_in_the_text_is_kept():
    rows = [("0.png", "a"), ("1.png", "-"), ("2.png", "b")]
    assert relabel(rows, ["a", "-", "b"]) == rows
