"""
Illumination normalization, grid-line suppression, and adaptive binarization.
"""

from pathlib import Path
from PIL import Image
import cv2
import numpy as np


def load_grayscale_image(path: Path) -> np.ndarray:
    """Load an image file as an 8-bit single-channel grayscale NumPy array."""
    with Image.open(path) as img:
        return np.array(img.convert("L"), dtype=np.uint8)


def make_proxy_image(gray: np.ndarray, max_side: int = 1800) -> tuple[np.ndarray, float]:
    """
    Downscale high-resolution scans (e.g., 35 MP) to a bounded proxy resolution
    for fast, scale-invariant layout and topological orientation analysis.

    Returns:
        (proxy_gray, scale_factor) where proxy_coords = full_coords * scale_factor.
    """
    h, w = gray.shape
    longest = max(h, w)
    if longest <= max_side or longest == 0:
        return gray.copy(), 1.0

    scale = max_side / float(longest)
    new_w = max(int(round(w * scale)), 1)
    new_h = max(int(round(h * scale)), 1)
    proxy = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return proxy, scale


def subtract_local_background(gray: np.ndarray, sigma: float) -> np.ndarray:
    """
    Compute a positive floating-point ink map in [0, 255] by subtracting a smooth
    Gaussian background estimate. Normalizes uneven scanner shadows and handles
    both faint pencil strokes (hd3) and heavy marker strokes (hd2).
    """
    gray_f = gray.astype(np.float32)
    local_bg = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(local_bg - gray_f, 0.0, 255.0)


def suppress_grid_lines_binary_layout(
    ink: np.ndarray,
    line_thr: float = 8.0,
    min_occupancy: float = 0.72,
) -> np.ndarray:
    """
    Fast O(WH) grid-line removal used during coarse layout & orientation detection.
    Suppresses straight horizontal and vertical lines (squared paper, table borders)
    with +/-1 px transverse tolerance for minor scan skew.
    """
    h, w = ink.shape
    span = max(min(h, w) // 12, 31) | 1
    clean = ink.copy()
    active = ink > line_thr

    # Horizontal rule detection
    act_h = active.copy()
    act_h[1:, :] |= active[:-1, :]
    act_h[:-1, :] |= active[1:, :]
    frac_h = cv2.boxFilter(
        act_h.astype(np.float32),
        ddepth=-1,
        ksize=(span, 1),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )
    clean[frac_h > min_occupancy] = 0.0

    # Vertical rule detection
    act_v = active.copy()
    act_v[:, 1:] |= active[:, :-1]
    act_v[:, :-1] |= active[:, 1:]
    frac_v = cv2.boxFilter(
        act_v.astype(np.float32),
        ddepth=-1,
        ksize=(1, span),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )
    clean[frac_v > min_occupancy] = 0.0
    return clean


def remove_grid_lines_preserving_strokes(
    ink: np.ndarray,
    cell_h: float,
    cell_w: float,
    line_thr: float = 6.0,
    min_occupancy: float = 0.78,
) -> np.ndarray:
    """
    Stroke-preserving grid-line removal for final full-resolution glyph extraction.

    Instead of zeroing line pixels (which would slice hairline gaps through characters
    that cross squared-paper rules), this estimates the baseline intensity of lines
    spanning >= 4 cells and subtracts only the rule intensity, keeping darker character
    crossings intact.
    """
    h, w = ink.shape
    span_x = min(max(int(round(cell_w * 4.0)), 35) | 1, max(w - 1, 3) | 1)
    span_y = min(max(int(round(cell_h * 4.0)), 35) | 1, max(h - 1, 3) | 1)
    clean = ink.copy()
    active = ink > line_thr

    # Horizontal grid rules spanning ~4 columns
    act_h = active.copy()
    act_h[1:, :] |= active[:-1, :]
    act_h[:-1, :] |= active[1:, :]
    frac_h = cv2.boxFilter(
        act_h.astype(np.float32), -1, (span_x, 1), normalize=True, borderType=cv2.BORDER_REPLICATE
    )
    # Morphological 1D opening along X suppresses narrow crossing character strokes in the line estimate
    cap_h = np.minimum(
        ink,
        cv2.erode(
            cv2.dilate(ink, np.ones((1, 5), np.float32)),
            np.ones((1, 15), np.float32),
        ),
    )
    est_h = cv2.boxFilter(cap_h, -1, (span_x, 1), normalize=True, borderType=cv2.BORDER_REPLICATE)
    mask_h = frac_h > min_occupancy
    clean[mask_h] = np.maximum(0.0, clean[mask_h] - 1.35 * est_h[mask_h] - 4.0)

    # Vertical grid rules spanning ~4 rows
    act_v = active.copy()
    act_v[:, 1:] |= active[:, :-1]
    act_v[:, :-1] |= active[:, 1:]
    frac_v = cv2.boxFilter(
        act_v.astype(np.float32), -1, (1, span_y), normalize=True, borderType=cv2.BORDER_REPLICATE
    )
    cap_v = np.minimum(
        ink,
        cv2.erode(
            cv2.dilate(ink, np.ones((5, 1), np.float32)),
            np.ones((15, 1), np.float32),
        ),
    )
    est_v = cv2.boxFilter(cap_v, -1, (1, span_y), normalize=True, borderType=cv2.BORDER_REPLICATE)
    mask_v = frac_v > min_occupancy
    clean[mask_v] = np.maximum(0.0, clean[mask_v] - 1.35 * est_v[mask_v] - 4.0)

    return clean


def compute_layout_ink_and_mask(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute grid-suppressed ink map and adaptive binary foreground mask (0 or 255)
    for connected-component grid localization and orientation analysis.
    """
    h, w = gray.shape
    sigma = max(min(h, w) / 45.0, 6.0)
    ink = subtract_local_background(gray, sigma=sigma)
    clean_ink = suppress_grid_lines_binary_layout(ink)

    pos = clean_ink[clean_ink > 5.0]
    if pos.size < 100:
        thr = 16.0
    else:
        thr = float(np.clip(np.percentile(pos, 45), 11.0, 38.0))

    mask = ((clean_ink > thr).astype(np.uint8)) * 255
    return clean_ink, mask
