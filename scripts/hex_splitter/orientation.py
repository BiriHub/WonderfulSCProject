"""
Steps 2 & 3: Grid axis alignment (16xN vs Nx16), sub-degree fine deskewing,
and reading-direction normalization (0 deg vs 180 deg) via adaptive
morphological closing, Zhang-Suen skeletonization, and Betti-1 hole matching.
"""

from dataclasses import dataclass
import cv2
import numpy as np

from . import EXPECTED_ROW_HOLES, NUM_CLASSES
from .grid_locator import extract_character_blobs, locate_character_grid
from .preprocessing import compute_layout_ink_and_mask, subtract_local_background
from .segmentation import refine_cut_boundaries


@dataclass(frozen=True)
class OrientationDiagnostics:
    """Diagnostic metadata produced by the orientation and deskew detector."""

    rotation_cw: int
    fine_skew_deg: float
    corr_upright: float
    corr_upside_down: float
    row_holes: tuple[int, ...]


def rotate_clockwise(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Rotate a 2D or 3D image array clockwise by 0, 90, 180, or 270 degrees."""
    deg = degrees_cw % 360
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img.copy()


def estimate_fine_skew_deg(
    oriented_proxy: np.ndarray,
    bbox: tuple[int, int, int, int],
    max_angle_deg: float = 6.0,
) -> float:
    """
    Estimate sub-degree rotational skew (within [-max_angle_deg, +max_angle_deg]
    for cv2.getRotationMatrix2D, i.e., counter-clockwise correction) on the grid ROI.

    Maximizes the sum of squared 1D projection derivatives along both X and Y, which
    peaks sharply when squared-paper rules and handwritten character rows are aligned
    strictly with the image axes. Runs on a <=640 px crop in ~25 ms.
    """
    px0, py0, px1, py1 = bbox
    h, w = oriented_proxy.shape
    pad = 24
    rx0, ry0 = max(0, px0 - pad), max(0, py0 - pad)
    rx1, ry1 = min(w, px1 + pad), min(h, py1 + pad)
    crop = oriented_proxy[ry0:ry1, rx0:rx1]
    if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
        return 0.0

    ch, cw = crop.shape
    if max(ch, cw) > 640:
        scale = 640.0 / float(max(ch, cw))
        crop = cv2.resize(
            crop,
            (max(int(round(cw * scale)), 1), max(int(round(ch * scale)), 1)),
            interpolation=cv2.INTER_AREA,
        )

    sigma = max(min(crop.shape) / 35.0, 6.0)
    ink = np.clip(subtract_local_background(crop, sigma=sigma), 0.0, 45.0)
    rh, rw = ink.shape
    center = (rw * 0.5, rh * 0.5)
    my, mx = max(2, rh // 14), max(2, rw // 14)
    if rh <= 2 * my + 4 or rw <= 2 * mx + 4:
        return 0.0

    def projection_sharpness(angle_deg: float) -> float:
        rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rotated = cv2.warpAffine(ink, rot_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0.0)
        inner = rotated[my:-my, mx:-mx]
        row_p = inner.mean(axis=1)
        col_p = inner.mean(axis=0)
        return float(np.sum(np.diff(row_p) ** 2) + np.sum(np.diff(col_p) ** 2))

    # Coarse sweep (0.25 deg step) followed by fine sweep (0.04 deg step)
    coarse_steps = int(round((2.0 * max_angle_deg) / 0.25)) + 1
    best_ang = max(
        np.linspace(-max_angle_deg, max_angle_deg, coarse_steps),
        key=lambda a: projection_sharpness(float(a)),
    )
    best_ang = max(
        np.linspace(float(best_ang) - 0.32, float(best_ang) + 0.32, 17),
        key=lambda a: projection_sharpness(float(a)),
    )
    return float(best_ang) if abs(float(best_ang)) >= 0.08 else 0.0


def deskew_image(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Apply fine sub-degree deskew rotation around the image center using bicubic
    interpolation and replicated border padding (avoids artificial dark triangles).
    """
    if abs(angle_deg) < 0.08:
        return gray
    h, w = gray.shape
    rot_mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(
        gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def zhang_suen_skeletonize(binary_01: np.ndarray, max_iter: int = 40) -> np.ndarray:
    """
    Vectorized Zhang-Suen homotopic thinning on a {0, 1} uint8 binary mask.

    Homotopic thinning reduces strokes to 1-pixel skeletons while strictly
    preserving 8-connected components and 4-connected enclosed holes (Euler
    characteristic chi = b0 - b1 is invariant).
    """
    skel = binary_01.copy().astype(np.uint8)
    skel[0, :] = 0
    skel[-1, :] = 0
    skel[:, 0] = 0
    skel[:, -1] = 0

    for _ in range(max_iter):
        changed = False
        for sub_iter in (0, 1):
            p2 = skel[:-2, 1:-1]
            p3 = skel[:-2, 2:]
            p4 = skel[1:-1, 2:]
            p5 = skel[2:, 2:]
            p6 = skel[2:, 1:-1]
            p7 = skel[2:, :-2]
            p8 = skel[1:-1, :-2]
            p9 = skel[:-2, :-2]
            center = skel[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            if sub_iter == 0:
                m1 = p2 * p4 * p6
                m2 = p4 * p6 * p8
            else:
                m1 = p2 * p4 * p8
                m2 = p2 * p6 * p8

            removable = (
                (center == 1)
                & (neighbors >= 2)
                & (neighbors <= 6)
                & (transitions == 1)
                & (m1 == 0)
                & (m2 == 0)
            )
            if np.any(removable):
                skel[1:-1, 1:-1][removable] = 0
                changed = True

        if not changed:
            break

    return skel


def count_topological_holes_per_row(
    grid_char_mask: np.ndarray,
    row_cuts: np.ndarray,
) -> np.ndarray:
    """
    Count enclosed topological loops (Betti-1) across each of the 16 candidate rows.
    Uses Distance-Transform stroke-width estimation so 3x3 elliptical closing only
    runs on thin strokes (radius < 2.2 px), followed by Zhang-Suen skeletonization.
    """
    padded = np.pad(
        (grid_char_mask > 0).astype(np.uint8) * 255,
        pad_width=2,
        mode="constant",
        constant_values=0,
    )

    dist = cv2.distanceTransform((padded > 0).astype(np.uint8), cv2.DIST_L2, 3)
    fg_radii = dist[padded > 0]
    median_radius = float(np.median(fg_radii)) if fg_radii.size > 0 else 1.5

    if median_radius < 2.2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, kernel)
    else:
        closed = padded

    skeleton = zhang_suen_skeletonize((closed > 0).astype(np.uint8)) * 255
    contours, hierarchy = cv2.findContours(skeleton, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    holes_per_row = np.zeros(NUM_CLASSES, dtype=np.float32)
    if hierarchy is None:
        return holes_per_row

    for idx, h_node in enumerate(hierarchy[0]):
        parent_idx = h_node[3]
        if parent_idx < 0:
            continue

        area = cv2.contourArea(contours[idx])
        _, y, bw, bh = cv2.boundingRect(contours[idx])
        if area < 2.0 or bw < 2 or bh < 2:
            continue

        center_y = (y + 0.5 * bh) - 2.0
        row_idx = int(np.clip(np.searchsorted(row_cuts[1:], center_y, side="right"), 0, NUM_CLASSES - 1))
        holes_per_row[row_idx] += 1.0

    return holes_per_row


def _score_horizontal_candidate(
    proxy_gray: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    """
    Deskew a horizontal candidate (rows along Y, columns along X) and evaluate
    16-row regularity + topological Betti-1 hole correlation.
    Returns:
        (axis_regularity_score, fine_skew_deg, corr_upright, corr_upside_down, row_holes)
    """
    _, mask = compute_layout_ink_and_mask(proxy_gray)
    blobs, char_mask = extract_character_blobs(mask)
    x0, y0, x1, y1 = locate_character_grid(blobs, mask.shape, oriented_horizontal=True)

    # Deskew BEFORE measuring row cuts and topological holes so skew up to +-6 deg
    # never smears adjacent rows across each other.
    skew_deg = estimate_fine_skew_deg(proxy_gray, (x0, y0, x1, y1))
    if abs(skew_deg) >= 0.08:
        work_gray = deskew_image(proxy_gray, skew_deg)
        _, mask = compute_layout_ink_and_mask(work_gray)
        blobs, char_mask = extract_character_blobs(mask)
        x0, y0, x1, y1 = locate_character_grid(blobs, mask.shape, oriented_horizontal=True)

    roi = char_mask[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 16 or roi.shape[1] < 16:
        return -1e9, skew_deg, 0.0, 0.0, np.zeros(NUM_CLASSES, dtype=np.float32)

    row_prof = np.sum(roi > 0, axis=1).astype(np.float32)
    row_cuts = refine_cut_boundaries(row_prof, NUM_CLASSES)
    holes = count_topological_holes_per_row(roi, row_cuts)

    h_norm = holes / (float(np.linalg.norm(holes)) + 1e-6)
    e_norm = float(np.linalg.norm(EXPECTED_ROW_HOLES))
    e_up = EXPECTED_ROW_HOLES / e_norm
    e_dn = EXPECTED_ROW_HOLES[::-1] / e_norm

    corr_up = float(np.dot(h_norm, e_up))
    corr_dn = float(np.dot(h_norm, e_dn))

    if float(np.sum(holes)) < 8.0:
        top_ink = float(np.mean(roi[row_cuts[0] : row_cuts[2]] > 0))
        bot_ink = float(np.mean(roi[row_cuts[14] : row_cuts[16]] > 0))
        ink_bias = (bot_ink - top_ink) / max(bot_ink + top_ink, 1e-6)
        corr_up += 0.35 * ink_bias
        corr_dn -= 0.35 * ink_bias

    mean_row = max(float(np.mean(row_prof)), 1.0)
    valley_vals = [
        float(np.mean(row_prof[max(0, c - 1) : min(len(row_prof), c + 2)]))
        for c in row_cuts[1:-1]
    ]
    valley_contrast = 1.0 - (float(np.mean(valley_vals)) / mean_row)
    axis_score = valley_contrast + 0.8 * max(corr_up, corr_dn)

    return axis_score, skew_deg, corr_up, corr_dn, holes


def detect_sheet_orientation(
    proxy_gray: np.ndarray,
    forced_rotation_cw: int | None = None,
) -> OrientationDiagnostics:
    """
    Determine both the coarse clockwise rotation (0, 90, 180, 270 deg) and the
    fine sub-degree deskew angle needed to bring the grid into canonical upright
    axis-aligned orientation.
    """
    if forced_rotation_cw is not None:
        rot = forced_rotation_cw % 360
        oriented = rotate_clockwise(proxy_gray, rot)
        _, skew, cu, cd, holes = _score_horizontal_candidate(oriented)
        return OrientationDiagnostics(
            rotation_cw=rot,
            fine_skew_deg=skew,
            corr_upright=cu,
            corr_upside_down=cd,
            row_holes=tuple(int(round(v)) for v in holes),
        )

    _, mask = compute_layout_ink_and_mask(proxy_gray)
    blobs, _ = extract_character_blobs(mask)
    x0, y0, x1, y1 = locate_character_grid(blobs, mask.shape, oriented_horizontal=False)
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)

    if bh > bw * 1.18:
        base_rot = 270
        horiz_proxy = rotate_clockwise(proxy_gray, 270)
        _, skew, cu, cd, holes = _score_horizontal_candidate(horiz_proxy)
    elif bw > bh * 1.18:
        base_rot = 0
        _, skew, cu, cd, holes = _score_horizontal_candidate(proxy_gray)
    else:
        s0, sk0, cu0, cd0, h0 = _score_horizontal_candidate(proxy_gray)
        s270, sk270, cu270, cd270, h270 = _score_horizontal_candidate(
            rotate_clockwise(proxy_gray, 270)
        )
        if s270 > s0:
            base_rot, skew, cu, cd, holes = 270, sk270, cu270, cd270, h270
        else:
            base_rot, skew, cu, cd, holes = 0, sk0, cu0, cd0, h0

    # Planar rotation around center commutes with 180-deg flip, so fine_skew_deg stays valid.
    final_rot = (base_rot + 180) % 360 if cd > cu else base_rot
    return OrientationDiagnostics(
        rotation_cw=final_rot,
        fine_skew_deg=skew,
        corr_upright=cu,
        corr_upside_down=cd,
        row_holes=tuple(int(round(v)) for v in holes),
    )
