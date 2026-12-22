"""Cut a photo of a handwritten page into words."""
import cv2
import numpy as np


def flatten(gray: np.ndarray) -> np.ndarray:
    """Remove shadows and uneven light so the paper is pure white."""
    size = max(31, gray.shape[1] // 20) | 1
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(3, size // 4) | 1
    paper = cv2.medianBlur(cv2.dilate(small, np.ones((k, k), np.uint8)), k)
    paper = cv2.resize(paper, (gray.shape[1], gray.shape[0]))
    out = cv2.divide(gray, paper, scale=255)
    out[out > 215] = 255
    return out


def segment_words(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Return word boxes (x, y, w, h) in reading order."""
    clean = flatten(gray)
    ink = cv2.threshold(clean, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    min_area = max(8, (gray.shape[1] // 400) ** 2)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not keep:
        return []
    def typical_height(ids):
        h = stats[ids, cv2.CC_STAT_HEIGHT]
        return float(np.median(h[h >= np.percentile(h, 40)]))

    # Desk edges and shadow borders touch the photo edge or are far bigger than letters.
    rows, cols = gray.shape
    inside = [i for i in keep
              if stats[i, cv2.CC_STAT_LEFT] > 1 and stats[i, cv2.CC_STAT_TOP] > 1
              and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] < cols - 1
              and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] < rows - 1]
    if not inside:
        return []
    limit = typical_height(inside)
    keep = [i for i in inside
            if stats[i, cv2.CC_STAT_HEIGHT] <= 4.5 * limit and stats[i, cv2.CC_STAT_WIDTH] <= 15 * limit]
    if not keep:
        return []
    text_h = typical_height(keep)
    ink = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
    kernel = np.ones((max(1, int(text_h * 0.2)), max(3, int(text_h * 0.6))), np.uint8)
    contours, _ = cv2.findContours(cv2.dilate(ink, kernel), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        ys, xs = np.nonzero(ink[y:y + h, x:x + w])
        if len(xs) == 0:
            continue
        bx, by = x + int(xs.min()), y + int(ys.min())
        bw, bh = int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1
        if bh < text_h * 0.5 and bw < text_h * 0.5:
            continue  # stray dot or dirt
        if bw < bh * 0.1:
            continue  # hairline, such as the edge of the paper
        boxes.append((bx, by, bw, bh))

    lines: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda b: b[1] + b[3] / 2):
        centre = box[1] + box[3] / 2
        if lines and centre - np.mean([b[1] + b[3] / 2 for b in lines[-1]]) < text_h * 0.9:
            lines[-1].append(box)
        else:
            lines.append([box])
    return [box for line in lines for box in sorted(line)]
