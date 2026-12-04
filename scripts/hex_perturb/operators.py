"""
Binary perturbation operators for 28x28 `.pbm` hexadecimal characters.

Implements:
  1. Contour-neighbor accretion (`perturb_contour_neighbors`): turns random
     8-connected background neighbors of ink pixels into ink.
  2. Contour-edge thinning (`erode_contour_pixels`): randomly drops outer contour
     ink pixels without erasing thin single-pixel strokes, simulating light pencil.
  3. Affine handwriting warp (`perturb_affine_binary`): small rotation, slant/shear,
     scaling, and shift (never horizontal/vertical flips, preserving 6/9, 2/5, E/3).
  4. Pixel-flip speckle noise (`perturb_pixel_flips`) & negative/noise generators
     (`generate_non_valid_variation`, `generate_random_noise_matrix`).
"""

from dataclasses import dataclass
import cv2
import numpy as np

from . import BG_PIXEL, IMG_SIZE, INK_PIXEL


@dataclass(frozen=True)
class PerturbConfig:
    """Hyperparameters controlling binary character perturbation."""

    mode: str = "combined"            # 'boundary', 'affine', 'noise', or 'combined'
    max_neighbor_adds: int = 12       # Max 8-connected background neighbors turned into ink
    max_contour_drops: int = 6        # Max outer ink contour pixels turned into background
    max_speckle_flips: int = 3        # Max random salt-and-pepper pixel flips across 28x28
    max_rotation_deg: float = 11.0    # Rotation range [-deg, +deg]
    max_shear: float = 0.14           # Horizontal slant range [-shear, +shear]
    scale_min: float = 0.90           # Min isotropic scale factor
    scale_max: float = 1.10           # Max isotropic scale factor
    max_shift_px: float = 1.8         # Translation range [-px, +px]


def get_8_neighbors(shape: tuple[int, int], row: int, col: int) -> list[tuple[int, int]]:
    """
    Return all valid 8-connected neighbor coordinates `(r, c)` around `(row, col)`.
    """
    rows, cols = shape
    neighbors: list[tuple[int, int]] = []
    for r in range(max(0, row - 1), min(rows, row + 2)):
        for c in range(max(0, col - 1), min(cols, col + 2)):
            if r != row or c != col:
                neighbors.append((r, c))
    return neighbors


def find_background_neighbors(matrix: np.ndarray, row: int, col: int) -> list[tuple[int, int]]:
    """
    Return 8-connected neighbors of `(row, col)` currently set to `BG_PIXEL` (0).
    """
    return [
        (r, c)
        for r, c in get_8_neighbors(matrix.shape, row, col)
        if matrix[r, c] == BG_PIXEL
    ]


def perturb_contour_neighbors(
    matrix: np.ndarray,
    rng: np.random.Generator,
    max_adds: int = 12,
    max_drops: int = 6,
) -> np.ndarray:
    """
    Perturb stroke contours using 8-neighbor growth plus optional safe outer-pixel dropout:
      - Accretion: picks random foreground (`INK_PIXEL`) coordinates and flips one
        of their 8-connected `BG_PIXEL` neighbors to `INK_PIXEL`, mimicking uneven
        pen pressure and ink spread.
      - Dropout: picks outer contour pixels that still have >= 3 ink neighbors
        (preserving thin 1px bridges) and flips them to `BG_PIXEL`, mimicking faint
        pencil gaps.
    """
    variation = matrix.copy()
    ink_coords = np.argwhere(variation == INK_PIXEL)
    if len(ink_coords) == 0:
        return variation

    # 1. Neighbor accretion
    if max_adds > 0:
        num_adds = int(rng.integers(1, max_adds + 1))
        chosen_indices = rng.integers(0, len(ink_coords), size=num_adds)
        for idx in chosen_indices:
            r, c = int(ink_coords[idx, 0]), int(ink_coords[idx, 1])
            bg_neighbors = find_background_neighbors(variation, r, c)
            if bg_neighbors:
                nr, nc = bg_neighbors[int(rng.integers(0, len(bg_neighbors)))]
                variation[nr, nc] = INK_PIXEL

    # 2. Safe contour thinning (never erases isolated/bridge pixels with < 3 ink neighbors)
    if max_drops > 0:
        num_drops = int(rng.integers(0, max_drops + 1))
        if num_drops > 0:
            # Find contour ink pixels adjacent to at least one background pixel
            eroded = cv2.erode(variation, np.ones((3, 3), dtype=np.uint8), iterations=1)
            contour_coords = np.argwhere((variation == INK_PIXEL) & (eroded == BG_PIXEL))
            if len(contour_coords) > 0:
                perm = rng.permutation(len(contour_coords))[:num_drops]
                for idx in perm:
                    r, c = int(contour_coords[idx, 0]), int(contour_coords[idx, 1])
                    ink_nb = sum(
                        1
                        for nr, nc in get_8_neighbors(variation.shape, r, c)
                        if variation[nr, nc] == INK_PIXEL
                    )
                    if ink_nb >= 3:
                        variation[r, c] = BG_PIXEL

    # Ensure outer 1px border stays clean background
    variation[0, :] = BG_PIXEL
    variation[-1, :] = BG_PIXEL
    variation[:, 0] = BG_PIXEL
    variation[:, -1] = BG_PIXEL
    return variation


def perturb_affine_binary(
    matrix: np.ndarray,
    rng: np.random.Generator,
    max_rotation_deg: float = 11.0,
    max_shear: float = 0.14,
    scale_min: float = 0.90,
    scale_max: float = 1.10,
    max_shift_px: float = 1.8,
) -> np.ndarray:
    """
    Apply continuous handwriting-style affine perturbation (rotation, slant, scale,
    translation) using bilinear sampling and threshold back to {0, 1}.
    Horizontal and vertical flips are strictly excluded to preserve class identity.
    """
    h, w = matrix.shape
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

    angle_rad = np.deg2rad(float(rng.uniform(-max_rotation_deg, max_rotation_deg)))
    scale = float(rng.uniform(scale_min, scale_max))
    shear = float(rng.uniform(-max_shear, max_shear))
    tx = float(rng.uniform(-max_shift_px, max_shift_px))
    ty = float(rng.uniform(-max_shift_px, max_shift_px))

    cos_a = float(np.cos(angle_rad)) * scale
    sin_a = float(np.sin(angle_rad)) * scale

    # Compose centered rotation + scale + horizontal shear + translation
    a00 = cos_a
    a01 = -sin_a + shear * scale
    a10 = sin_a
    a11 = cos_a

    b0 = cx - (a00 * cx + a01 * cy) + tx
    b1 = cy - (a10 * cx + a11 * cy) + ty
    affine_mat = np.array([[a00, a01, b0], [a10, a11, b1]], dtype=np.float32)

    warped = cv2.warpAffine(
        matrix.astype(np.float32),
        affine_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    # Randomize threshold slightly in [0.40, 0.58] to mimic natural stroke-width variation
    thr = float(rng.uniform(0.40, 0.58))
    out = np.where(warped >= thr, INK_PIXEL, BG_PIXEL).astype(np.uint8)

    # Guard against accidental empty output on ultra-thin glyphs ('1')
    if int(np.sum(out)) < 4:
        return matrix.copy()
    return out


def perturb_pixel_flips(
    matrix: np.ndarray,
    rng: np.random.Generator,
    max_flips: int = 3,
) -> np.ndarray:
    """
    Flip `0..max_flips` random pixels (`1 - pixel`), simulating scanner dust or
    isolated bit errors while preserving character legibility.
    """
    if max_flips <= 0:
        return matrix.copy()

    variation = matrix.copy()
    h, w = variation.shape
    num_flips = int(rng.integers(0, max_flips + 1))
    if num_flips == 0:
        return variation

    flat_indices = rng.choice(h * w, size=min(num_flips, h * w), replace=False)
    for flat_idx in flat_indices:
        r, c = divmod(int(flat_idx), w)
        variation[r, c] = 1 - variation[r, c]
    return variation


def generate_valid_perturbation(
    matrix: np.ndarray,
    cfg: PerturbConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a label-preserving perturbed 28x28 binary character according to `cfg.mode`:
      - 'boundary': 8-neighbor contour accretion & safe contour dropout
      - 'affine':   Continuous rotation + slant + scale + shift re-binarized to {0, 1}
      - 'noise':    Boundary accretion + random pixel-flip speckle noise
      - 'combined': Affine jitter -> boundary neighbor perturbation -> light speckle
    """
    if cfg.mode == "boundary":
        return perturb_contour_neighbors(
            matrix, rng, max_adds=cfg.max_neighbor_adds, max_drops=cfg.max_contour_drops
        )
    if cfg.mode == "affine":
        return perturb_affine_binary(
            matrix,
            rng,
            max_rotation_deg=cfg.max_rotation_deg,
            max_shear=cfg.max_shear,
            scale_min=cfg.scale_min,
            scale_max=cfg.scale_max,
            max_shift_px=cfg.max_shift_px,
        )
    if cfg.mode == "noise":
        out = perturb_contour_neighbors(
            matrix, rng, max_adds=cfg.max_neighbor_adds, max_drops=0
        )
        return perturb_pixel_flips(out, rng, max_flips=max(cfg.max_speckle_flips, 4))

    # Default 'combined': geometric jitter + neighbor perturbation + light speckle
    out = perturb_affine_binary(
        matrix,
        rng,
        max_rotation_deg=cfg.max_rotation_deg,
        max_shear=cfg.max_shear,
        scale_min=cfg.scale_min,
        scale_max=cfg.scale_max,
        max_shift_px=cfg.max_shift_px,
    )
    out = perturb_contour_neighbors(
        out, rng, max_adds=cfg.max_neighbor_adds, max_drops=cfg.max_contour_drops
    )
    return perturb_pixel_flips(out, rng, max_flips=cfg.max_speckle_flips)


def generate_non_valid_variation(
    matrix: np.ndarray,
    rng: np.random.Generator,
    num_flips: int = 120,
) -> np.ndarray:
    """
    Heavily flips `num_flips` random pixels across the 28x28 canvas to produce
    corrupted out-of-distribution negative samples (for binary digit-vs-non-digit tasks).
    """
    variation = matrix.copy()
    h, w = variation.shape
    chosen = rng.choice(h * w, size=min(num_flips, h * w), replace=False)
    for flat_idx in chosen:
        r, c = divmod(int(flat_idx), w)
        variation[r, c] = 1 - variation[r, c]
    return variation


def generate_random_noise_matrix(
    rng: np.random.Generator,
    size: int = IMG_SIZE,
    ink_prob: float = 0.20,
) -> np.ndarray:
    """
    Generate a pure random Bernoulli {0, 1} matrix of shape `(size, size)`.
    """
    return (rng.random((size, size)) < ink_prob).astype(np.uint8)
