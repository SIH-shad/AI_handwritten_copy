"""Cut single characters from pages with a known layout."""
import cv2
import numpy as np

from hw.segment import flatten

LAYOUTS = {
    "letters1": ["abcdefg", "hijklmn", "opqrstu", "vwxyz", "ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "YZ"],
    "letters2": ["abcdefghij", "klmnopqrs", "tuvwxyz", "abcdefgh", "ijklmnop", "qrstuvwx", "yz"],
    "digits": ["012345", "6789", "012345", "6789", ".,?!:;'\"", "-()", ".,?!:;'\"", "-()"],
}


def character_boxes(gray: np.ndarray, rows: list[str]):
    """Return (clean page, [(char, x, y, w, h, baseline)]). Raises if the count is wrong."""
    clean = flatten(gray)
    ink = cv2.threshold(clean, 190, 255, cv2.THRESH_BINARY_INV)[1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    h_img, w_img = gray.shape
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        m = w_img // 50  # spiral holes sit wholly inside this side strip
        edge = x <= 2 or y <= 2 or x + w >= w_img - 2 or y + h >= h_img - 2 or x >= w_img - m or x + w <= m
        if edge or area < 12 or w > w_img * 0.15 or h > h_img * 0.15:
            ink[labels == i] = 0
    # Join the parts of one character (dot of i, two strokes of a quote).
    joined = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 37)))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        ys, xs = np.nonzero(ink[y:y + h, x:x + w])
        if len(xs):
            boxes.append((x + xs.min(), y + ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1))

    expected = sum(map(len, rows))
    if len(boxes) != expected:
        raise ValueError(f"Expected {expected} characters, found {len(boxes)}.")
    boxes.sort(key=lambda b: b[1] + b[3] / 2)
    out, start = [], 0
    for text in rows:
        row = sorted(boxes[start:start + len(text)])
        start += len(text)
        # Baseline: a straight line through the bottoms of characters that sit on it.
        sits = [(x + w / 2, y + h) for ch, (x, y, w, h) in zip(text, row) if ch not in "gjpqy,;'\"-()"]
        if len(sits) >= 3:
            slope, start_y = np.polyfit(*zip(*sits), 1)
        else:
            slope, start_y = 0, np.median([b for _, b in sits]) if sits else max(y + h for _, y, _, h in row)
        for ch, (x, y, w, h) in zip(text, row):
            out.append((ch, int(x), int(y), int(w), int(h), float(slope * (x + w / 2) + start_y)))
    return clean, out
