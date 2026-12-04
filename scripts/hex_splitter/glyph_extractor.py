"""
Step 4: Original character extraction, MNIST-style 28x28 center-of-mass
normalization, perceptual duplicate hashing, and PBM / PNG export.
"""

from dataclasses import dataclass
from pathlib import Path
from PIL import Image
import cv2
import numpy as np

from . import GLYPH_BOX_SIZE, IMG_SIZE, NUM_CLASSES, SHEET_ROW_ORDER
from .grid_locator import extract_character_blobs, locate_character_grid
from .orientation import (
    OrientationDiagnostics,
    deskew_image,
    detect_sheet_orientation,
    rotate_clockwise,
)
from .preprocessing import (
    compute_layout_ink_and_mask,
    make_proxy_image,
    remove_grid_lines_preserving_strokes,
    subtract_local_background,
)
from .segmentation import estimate_column_count, fit_periodic_grid_cuts


@dataclass
class ExtractedGlyph:
    """Normalized 28x28 character ready for dataset export."""

    label: str
    row: int
    col: int
    gray_28: np.ndarray    # uint8 (28, 28) in [0..255], 0=black bg, 255=white ink
    binary_28: np.ndarray  # uint8 (28, 28) in {0, 255}, 1-bit mask for PBM export


@dataclass
class SheetSplitResult:
    """Full output of splitting a single scanned sheet."""

    glyphs: list[ExtractedGlyph]
    diagnostics: OrientationDiagnostics
    detected_cols: int
    skipped_empty: int
    perceptual_hash: int
    debug_overlay_rgb: np.ndarray | None


def normalize_cell_glyph(
    cell_ink: np.ndarray,
    cell_raw: np.ndarray,
    trim_fraction: float = 0.03,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Extract and normalize a single cell from the ORIGINAL (un-dilated, un-skeletonized)
    stroke-preserved ink map into a 28x28 canvas:
      1. Trim a minimal `trim_fraction` cell border (default 3% because periodic cuts
         already sit on the grid lines, avoiding clipped strokes like 'F' or 'E').
      2. Reject empty or low-contrast cells.
      3. Remove tiny isolated border specks while keeping multi-stroke glyphs intact.
      4. Scale proportionally into a 20x20 box (4px margin per side).
      5. Align the grayscale ink center of mass to (13.5, 13.5) on a 28x28 canvas.
      6. Produce both 8-bit grayscale (PNG) and Otsu-thresholded 1-bit binary (PBM).
    """
    ch, cw = cell_ink.shape
    if ch < 6 or cw < 6:
        return None

    tx, ty = int(cw * trim_fraction), int(ch * trim_fraction)
    ink = cell_ink[ty : ch - ty, tx : cw - tx]
    raw = cell_raw[ty : ch - ty, tx : cw - tx]
    rh, rw = ink.shape
    if rh < 4 or rw < 4:
        return None

    bg_est = float(np.percentile(raw, 85))
    raw_contrast = bg_est - float(np.min(raw))
    peak_ink = float(np.percentile(ink, 99.5)) if ink.size > 0 else 0.0
    if max(raw_contrast, peak_ink) < 14.0 or peak_ink < 10.0:
        return None

    noise_floor = max(peak_ink * 0.24, 7.0)
    norm = np.clip((ink - noise_floor) / max(peak_ink - noise_floor, 1.0), 0.0, 1.0)

    active = norm > 0.15
    min_pixels = max(int(rh * rw * 0.008), 5)
    if int(np.count_nonzero(active)) < min_pixels:
        return None

    # Suppress tiny disconnected border slivers without harming detached crossbars
    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
        active.astype(np.uint8), connectivity=8
    )
    if num_cc > 1:
        max_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
        keep = np.zeros(num_cc, dtype=bool)
        for idx in range(1, num_cc):
            bx, by, bw, bh, area = (int(v) for v in stats[idx])
            touches_edge = bx == 0 or by == 0 or (bx + bw) >= rw or (by + bh) >= rh
            if area >= max(int(max_area * 0.08), 3) and not (
                touches_edge and area < max_area * 0.25
            ):
                keep[idx] = True
        filtered = keep[cc_labels]
        if np.any(filtered):
            norm = np.where(filtered, norm, 0.0)
            active = norm > 0.15

    ys, xs = np.nonzero(active)
    if ys.size == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    tight = norm[y0:y1, x0:x1]
    bh, bw = tight.shape

    scale = float(GLYPH_BOX_SIZE) / float(max(bh, bw))
    new_w = int(np.clip(round(bw * scale), 1, GLYPH_BOX_SIZE))
    new_h = int(np.clip(round(bh * scale), 1, GLYPH_BOX_SIZE))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    scaled = cv2.resize(tight, (new_w, new_h), interpolation=interp)

    # Stretch intensity so faint pencil strokes (hd3) match bold marker strokes (hd2)
    p99 = float(np.percentile(scaled, 99)) if scaled.size > 0 else 1.0
    if p99 > 0.05:
        scaled = np.clip(scaled / p99, 0.0, 1.0)

    moments = cv2.moments(scaled)
    if moments["m00"] < 1e-4:
        return None

    com_x = moments["m10"] / moments["m00"]
    com_y = moments["m01"] / moments["m00"]
    target_center = (IMG_SIZE - 1) / 2.0  # 13.5

    off_x = int(np.clip(round(target_center - com_x), 0, IMG_SIZE - new_w))
    off_y = int(np.clip(round(target_center - com_y), 0, IMG_SIZE - new_h))

    canvas = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = scaled
    gray_28 = np.round(canvas * 255.0).astype(np.uint8)

    otsu_thr, _ = cv2.threshold(gray_28, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bin_thr = float(np.clip(otsu_thr, 55.0, 145.0))
    binary_28 = ((gray_28 >= bin_thr).astype(np.uint8)) * 255

    return gray_28, binary_28


def compute_grid_ahash(grid_raw: np.ndarray) -> int:
    """Compute a 64-bit average perceptual hash of the oriented grid ROI to detect rotated duplicates."""
    small = cv2.resize(grid_raw, (8, 8), interpolation=cv2.INTER_AREA)
    bits = (small > np.mean(small)).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return val


def hamming_distance_u64(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit perceptual hashes."""
    return (a ^ b).bit_count()


def save_pbm(path: Path, binary_28: np.ndarray, ascii_p1: bool = False) -> None:
    """
    Save a {0, 255} 28x28 glyph (255 = white ink, 0 = black background) as `.pbm`.
    Uses compact binary P4 by default (121 bytes per glyph), or ASCII P1 when `ascii_p1=True`.
    """
    if ascii_p1:
        bits = np.where(binary_28 > 127, "0", "1")
        lines = ["P1", f"{IMG_SIZE} {IMG_SIZE}"]
        lines.extend(" ".join(row) for row in bits)
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
    else:
        Image.fromarray(binary_28, mode="L").convert("1").save(path, format="PPM")


def save_png(path: Path, gray_28: np.ndarray) -> None:
    """Save an 8-bit 28x28 grayscale glyph as `.png`."""
    Image.fromarray(gray_28, mode="L").save(path, format="PNG")


def process_sheet(
    gray_full: np.ndarray,
    forced_rotation_cw: int | None = None,
    generate_debug: bool = False,
) -> SheetSplitResult:
    """
    Execute the complete 4-stage pipeline on a scanned sheet:
      1. Proxy downscaling + blob density localization
      2. Horizontal (16xN) vs Vertical (Nx16) axis alignment + sub-degree deskewing
      3. Reading-direction verification via adaptive closing + Zhang-Suen skeletonization + Betti-1 holes
      4. Full-resolution deskewed periodic lattice fitting & stroke-preserving 28x28 extraction
    """
    proxy, _ = make_proxy_image(gray_full, max_side=1800)
    diag = detect_sheet_orientation(proxy, forced_rotation_cw=forced_rotation_cw)

    # Rotate once by 0/90/180/270 (lossless) and once by fine sub-degree skew (single bicubic pass)
    oriented_full = rotate_clockwise(gray_full, diag.rotation_cw)
    deskewed_full = deskew_image(oriented_full, diag.fine_skew_deg)
    full_h, full_w = deskewed_full.shape

    # Locate grid ROI & periodic lattice cuts on the deskewed upright proxy
    deskewed_proxy, proxy_scale = make_proxy_image(deskewed_full, max_side=1800)
    clean_p, mask_p = compute_layout_ink_and_mask(deskewed_proxy)
    blobs_p, char_mask_p = extract_character_blobs(mask_p)
    px0, py0, px1, py1 = locate_character_grid(blobs_p, mask_p.shape, oriented_horizontal=True)

    # Expand search window slightly (~0.9 cell) so periodic lattice locks onto outer cell borders
    cell_est = max((py1 - py0) / float(NUM_CLASSES), 8.0)
    pad_xy = int(round(cell_est * 0.9))
    sx0 = max(0, px0 - pad_xy)
    sy0 = max(0, py0 - pad_xy)
    sx1 = min(deskewed_proxy.shape[1], px1 + pad_xy)
    sy1 = min(deskewed_proxy.shape[0], py1 + pad_xy)

    roi_char = char_mask_p[sy0:sy1, sx0:sx1]
    row_prof = np.sum(roi_char > 0, axis=1).astype(np.float32)

    # Pure squared-paper rule energy = raw_ink - suppressed_clean_ink
    sigma_p = max(min(deskewed_proxy.shape) / 45.0, 6.0)
    raw_ink_p = subtract_local_background(deskewed_proxy[sy0:sy1, sx0:sx1], sigma=sigma_p)
    rules_only = np.maximum(0.0, raw_ink_p - clean_p[sy0:sy1, sx0:sx1])
    row_rule = rules_only.mean(axis=1)
    col_rule = rules_only.mean(axis=0)

    row_cuts_abs = sy0 + fit_periodic_grid_cuts(row_prof, row_rule, NUM_CLASSES)

    tight_col_prof = np.sum(char_mask_p[row_cuts_abs[0] : row_cuts_abs[-1], px0:px1] > 0, axis=0).astype(
        np.float32
    )
    detected_cols = estimate_column_count(
        tight_col_prof,
        row_height=(row_cuts_abs[-1] - row_cuts_abs[0]) / float(NUM_CLASSES),
    )

    col_prof = np.sum(char_mask_p[row_cuts_abs[0] : row_cuts_abs[-1], sx0:sx1] > 0, axis=0).astype(
        np.float32
    )
    col_cuts_abs = sx0 + fit_periodic_grid_cuts(col_prof, col_rule, detected_cols)

    # Map periodic grid ROI & cut lines back to full-resolution coordinates
    inv_scale = 1.0 / proxy_scale
    fx0 = max(0, int(round(col_cuts_abs[0] * inv_scale)))
    fy0 = max(0, int(round(row_cuts_abs[0] * inv_scale)))
    fx1 = min(full_w, int(round(col_cuts_abs[-1] * inv_scale)))
    fy1 = min(full_h, int(round(row_cuts_abs[-1] * inv_scale)))

    grid_raw = deskewed_full[fy0:fy1, fx0:fx1]
    phash = compute_grid_ahash(grid_raw)

    cell_h = grid_raw.shape[0] / float(NUM_CLASSES)
    cell_w = grid_raw.shape[1] / float(detected_cols)
    bg_sigma = max(min(cell_h, cell_w) * 0.85, 12.0)

    raw_ink = subtract_local_background(grid_raw, sigma=bg_sigma)
    clean_grid_ink = remove_grid_lines_preserving_strokes(raw_ink, cell_h=cell_h, cell_w=cell_w)

    row_cuts_full = np.clip(
        np.round((row_cuts_abs - row_cuts_abs[0]) * inv_scale).astype(np.int32),
        0,
        grid_raw.shape[0],
    )
    col_cuts_full = np.clip(
        np.round((col_cuts_abs - col_cuts_abs[0]) * inv_scale).astype(np.int32),
        0,
        grid_raw.shape[1],
    )

    glyphs: list[ExtractedGlyph] = []
    skipped_empty = 0

    for r in range(NUM_CLASSES):
        label = SHEET_ROW_ORDER[r]
        cy0, cy1 = int(row_cuts_full[r]), int(row_cuts_full[r + 1])
        for c in range(detected_cols):
            cx0, cx1 = int(col_cuts_full[c]), int(col_cuts_full[c + 1])
            if (cx1 - cx0) <= 4 or (cy1 - cy0) <= 4:
                skipped_empty += 1
                continue

            normalized = normalize_cell_glyph(
                clean_grid_ink[cy0:cy1, cx0:cx1],
                grid_raw[cy0:cy1, cx0:cx1],
            )
            if normalized is None:
                skipped_empty += 1
            else:
                gray_28, bin_28 = normalized
                glyphs.append(
                    ExtractedGlyph(
                        label=label,
                        row=r,
                        col=c,
                        gray_28=gray_28,
                        binary_28=bin_28,
                    )
                )

    debug_rgb = None
    if generate_debug:
        debug_rgb = cv2.cvtColor(deskewed_proxy, cv2.COLOR_GRAY2RGB)
        gx0 = min(max(int(col_cuts_abs[0]), 0), debug_rgb.shape[1] - 1)
        gx1 = min(max(int(col_cuts_abs[-1]), 0), debug_rgb.shape[1] - 1)
        gy0 = min(max(int(row_cuts_abs[0]), 0), debug_rgb.shape[0] - 1)
        gy1 = min(max(int(row_cuts_abs[-1]), 0), debug_rgb.shape[0] - 1)
        for rc in row_cuts_abs:
            y = min(max(int(rc), 0), debug_rgb.shape[0] - 1)
            cv2.line(debug_rgb, (gx0, y), (gx1, y), (230, 40, 40), thickness=2)
        for cc in col_cuts_abs:
            x = min(max(int(cc), 0), debug_rgb.shape[1] - 1)
            cv2.line(debug_rgb, (x, gy0), (x, gy1), (40, 90, 230), thickness=2)

    return SheetSplitResult(
        glyphs=glyphs,
        diagnostics=diag,
        detected_cols=detected_cols,
        skipped_empty=skipped_empty,
        perceptual_hash=phash,
        debug_overlay_rgb=debug_rgb,
    )
