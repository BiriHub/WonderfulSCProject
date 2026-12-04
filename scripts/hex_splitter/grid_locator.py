"""
Step 1: Character-grid localization via connected-component filtering
and two-stage spatial density / orthogonal span-coverage clustering.
"""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class CharBlob:
    """Bounding box and pixel area of a character-compatible connected component."""

    x: int
    y: int
    w: int
    h: int
    area: int
    label_id: int

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h


def extract_character_blobs(mask: np.ndarray) -> tuple[list[CharBlob], np.ndarray]:
    """
    Extract connected components compatible with handwritten glyphs while rejecting:
      - Outer 0.8% scanner border artifacts and binder holes
      - Solid black corner calibration squares (Scribzee markers in hd1, hd4: solidity >= 0.80)
      - Oversized corporate logos (e.g., Brose header in hd6) and residual long rules
      - Tiny 1-2 px sensor dust
    """
    h, w = mask.shape
    mx, my = int(w * 0.008), int(h * 0.008)
    trimmed = mask.copy()
    if my > 0:
        trimmed[:my, :] = 0
        trimmed[h - my :, :] = 0
    if mx > 0:
        trimmed[:, :mx] = 0
        trimmed[:, w - mx :] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(trimmed, connectivity=8)
    min_dim = max(int(min(h, w) * 0.004), 3)
    max_dim = max(int(min(h, w) * 0.09), 32)

    blobs: list[CharBlob] = []
    for label_id in range(1, num_labels):
        x, y, bw, bh, area = (int(v) for v in stats[label_id])
        if bw < 2 or bh < 2 or max(bw, bh) < min_dim or bw > max_dim or bh > max_dim or area < 6:
            continue

        aspect = max(bw, bh) / float(max(min(bw, bh), 1))
        solidity = area / float(bw * bh)
        is_solid_square = aspect < 2.0 and bw >= min_dim and bh >= min_dim and solidity >= 0.80
        if aspect >= 9.0 or is_solid_square:
            continue

        blobs.append(CharBlob(x=x, y=y, w=bw, h=bh, area=area, label_id=label_id))

    keep_lut = np.zeros(num_labels, dtype=np.uint8)
    for b in blobs:
        keep_lut[b.label_id] = 255
    char_mask = keep_lut[labels]
    return blobs, char_mask


def find_densest_contiguous_band(profile: np.ndarray, max_gap: int) -> tuple[int, int]:
    """
    Find the 1D interval [start, end] maximizing total density while bridging
    inter-row / inter-column gaps up to `max_gap` pixels.
    """
    n = len(profile)
    best = (0, max(n - 1, 0))
    best_score = 0.0
    i = 0

    while i < n:
        if profile[i] <= 0:
            i += 1
            continue
        start = end = i
        score = 0.0
        gap = 0
        while i < n:
            if profile[i] > 0:
                score += float(profile[i])
                end = i
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            i += 1

        if score > best_score:
            best_score = score
            best = (start, end)

    return best


def locate_character_grid(
    blobs: list[CharBlob],
    image_shape: tuple[int, int],
    oriented_horizontal: bool = False,
) -> tuple[int, int, int, int]:
    """
    Locate the bounding box (x0, y0, x1, y1) of the 16 x N character grid.

    Two-stage density clustering:
      1. Coarse 1D blob-overlap histograms isolate the main character region from
         distant signatures, student IDs, and legal footers.
      2. Orthogonal bin-coverage filtering verifies that every retained row/column
         spans >= 55% of the orthogonal grid extent. This cleanly strips adjacent
         sparse headers (e.g., 'Datum/Date | Proj.-Nr.' on hd6) and nearby corner
         signatures (e.g., 'Juntong Hou' on hd7) while keeping tiny glyphs (hd8).
    """
    h, w = image_shape
    if len(blobs) < 30:
        return (w // 20, h // 20, (w * 19) // 20, (h * 19) // 20)

    sizes = sorted(max(b.w, b.h) for b in blobs)
    med_size = max(sizes[len(sizes) // 2], 6)

    # Pass 1: Coarse 1D density projections
    hist_x = np.zeros(w, dtype=np.int32)
    hist_y = np.zeros(h, dtype=np.int32)
    for b in blobs:
        hist_x[b.x : b.x + b.w] += 1
        hist_y[b.y : b.y + b.h] += 1

    x0, x1 = find_densest_contiguous_band(np.where(hist_x >= 3, hist_x, 0), int(med_size * 2.6))
    y0, y1 = find_densest_contiguous_band(np.where(hist_y >= 3, hist_y, 0), int(med_size * 2.6))

    in_blobs = [b for b in blobs if x0 <= b.cx <= x1 and y0 <= b.cy <= y1]
    if len(in_blobs) < 30:
        return (x0, y0, x1, y1)

    # Pass 2: Orthogonal bin-coverage validation
    if oriented_horizontal:
        nbins_x, nbins_y = 30, 16
        slack_x, slack_y = max(med_size // 2, 4), 0
    else:
        nbins_x, nbins_y = 24, 24
        slack_x, slack_y = max(med_size // 3, 3), max(med_size // 3, 3)

    span_w = max(x1 - x0, 1)
    span_h = max(y1 - y0, 1)

    y_bin_occ = np.zeros((h, nbins_x), dtype=bool)
    x_bin_occ = np.zeros((w, nbins_y), dtype=bool)
    for b in in_blobs:
        bx0 = int(np.clip((b.x - x0) * nbins_x / span_w, 0, nbins_x - 1))
        bx1 = int(np.clip((b.x + b.w - x0) * nbins_x / span_w, 0, nbins_x - 1))
        by0 = int(np.clip((b.y - y0) * nbins_y / span_h, 0, nbins_y - 1))
        by1 = int(np.clip((b.y + b.h - y0) * nbins_y / span_h, 0, nbins_y - 1))

        ys0, ys1 = max(0, b.y - slack_y), min(h, b.y + b.h + slack_y)
        xs0, xs1 = max(0, b.x - slack_x), min(w, b.x + b.w + slack_x)
        y_bin_occ[ys0:ys1, bx0 : bx1 + 1] = True
        x_bin_occ[xs0:xs1, by0 : by1 + 1] = True

    kernel_5 = np.ones(5, dtype=np.float32) / 5.0
    y_cov = np.convolve(np.sum(y_bin_occ, axis=1) / float(nbins_x), kernel_5, mode="same")
    x_cov = np.convolve(np.sum(x_bin_occ, axis=1) / float(nbins_y), kernel_5, mode="same")

    y0_ref, y1_ref = find_densest_contiguous_band(
        np.where(y_cov >= 0.55, y_cov * 100.0, 0.0), int(med_size * 2.2)
    )
    x0_ref, x1_ref = find_densest_contiguous_band(
        np.where(x_cov >= 0.55, x_cov * 100.0, 0.0), int(med_size * 2.2)
    )

    refined = [b for b in in_blobs if x0_ref <= b.cx <= x1_ref and y0_ref <= b.cy <= y1_ref]
    final_blobs = refined if len(refined) >= 100 else in_blobs

    rx0 = min(b.x for b in final_blobs)
    ry0 = min(b.y for b in final_blobs)
    rx1 = max(b.x + b.w for b in final_blobs)
    ry1 = max(b.y + b.h for b in final_blobs)
    pad = max(med_size // 3, 3)

    return (
        max(0, rx0 - pad),
        max(0, ry0 - pad),
        min(w, rx1 + pad),
        min(h, ry1 + pad),
    )
