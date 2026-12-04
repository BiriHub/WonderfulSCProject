"""
Segmentation of an oriented 16 x N character grid into individual cells
via sub-pixel autocorrelation pitch estimation, periodic lattice fitting,
and valley-seeking refinement.
"""

import cv2
import numpy as np


def estimate_column_count(col_profile: np.ndarray, row_height: float) -> int:
    """
    Estimate the number of columns N in a 16 x N character grid without hardcoding 30.
    Computes the normalized autocorrelation of the vertical ink projection within
    [0.65 * row_height, 1.35 * row_height] and refines the peak lag parabolically.
    """
    n = len(col_profile)
    if n < 16 or row_height <= 1.0:
        return 30

    centered = col_profile.astype(np.float64) - float(np.mean(col_profile))
    min_lag = max(int(round(row_height * 0.65)), 8)
    max_lag = min(int(round(row_height * 1.35)), n // 4)
    if min_lag > max_lag:
        return int(np.clip(round(n / row_height), 15, 40))

    best_lag = int(round(row_height))
    best_corr = -1e18
    corrs: dict[int, float] = {}

    for lag in range(min_lag, max_lag + 1):
        c = float(np.dot(centered[:-lag], centered[lag:])) / max(n - lag, 1)
        corrs[lag] = c
        if c > best_corr:
            best_corr = c
            best_lag = lag

    # Parabolic sub-pixel interpolation around the autocorrelation maximum
    pitch = float(best_lag)
    if min_lag < best_lag < max_lag:
        c_prev = corrs[best_lag - 1]
        c_curr = corrs[best_lag]
        c_next = corrs[best_lag + 1]
        denom = c_prev - 2.0 * c_curr + c_next
        if abs(denom) > 1e-9:
            pitch += 0.5 * (c_prev - c_next) / denom

    return int(np.clip(round(n / max(pitch, 1.0)), 15, 40))


def refine_cut_boundaries(profile: np.ndarray, count: int) -> np.ndarray:
    """
    Place `count + 1` cut lines (0..len(profile)) by searching for the minimum-ink
    valley within +/-25% of each ideal uniform grid boundary.
    """
    length = len(profile)
    step = length / float(count)
    radius = int(step * 0.25)
    mean_val = max(float(np.mean(profile)), 1.0)

    cuts = [0]
    for k in range(1, count):
        ideal = int(round(k * step))
        lo = max(1, ideal - radius)
        hi = min(length - 1, ideal + radius)
        if lo >= hi:
            cuts.append(ideal)
            continue

        positions = np.arange(lo, hi + 1)
        penalty = np.abs(positions - ideal) * (0.02 * mean_val)
        scores = profile[lo : hi + 1] + penalty
        cuts.append(int(positions[np.argmin(scores)]))

    cuts.append(length)
    return np.array(cuts, dtype=np.int32)


def fit_periodic_grid_cuts(
    char_profile: np.ndarray,
    rule_profile: np.ndarray | None,
    count: int,
) -> np.ndarray:
    """
    Fit a periodic lattice `offset + k * pitch` (k = 0..count) over an expanded
    1D search window around the grid.

    Advantages over clamping cuts to a tight blob bounding box:
      1. Avoids asymmetric row-0 / row-15 padding (e.g., narrow '1' glyphs leaving
         whitespace above, which previously bloated row 0 and squeezed later rows).
      2. When squared-paper rules exist (`rule_profile`), locks all `count + 1`
         cuts onto the printed horizontal/vertical paper rules across the entire grid.
      3. When no paper rules exist (blank paper / synthetic sheets), fits the best
         uniform pitch and applies a bounded +/-10% internal valley micro-nudge.
    """
    n = len(char_profile)
    peak = float(np.max(char_profile)) if n > 0 else 0.0
    if peak <= 0.0 or n <= count:
        return np.linspace(0, max(n - 1, 1), count + 1).round().astype(np.int32)

    active_idx = np.nonzero(char_profile > peak * 0.08)[0]
    if active_idx.size < count:
        return np.linspace(0, n - 1, count + 1).round().astype(np.int32)

    a0, a1 = float(active_idx[0]), float(active_idx[-1])
    pitch0 = max(a1 - a0, float(count)) / float(count)
    mid_est = 0.5 * (a0 + a1)

    smooth_char = cv2.GaussianBlur(
        char_profile.astype(np.float32).reshape(-1, 1), (1, 5), 0
    ).flatten()

    has_rules = (
        rule_profile is not None
        and len(rule_profile) == n
        and float(np.percentile(rule_profile, 95)) > 0.35
    )
    if has_rules and rule_profile is not None:
        smooth_rule = cv2.GaussianBlur(
            rule_profile.astype(np.float32).reshape(-1, 1), (1, 3), 0
        ).flatten()
        pos_char = smooth_char[smooth_char > 0]
        pos_rule = smooth_rule[smooth_rule > 0]
        if pos_char.size > 0 and pos_rule.size > 0:
            smooth_rule = smooth_rule * (float(np.mean(pos_char)) / float(np.mean(pos_rule)))
        else:
            has_rules = False
            smooth_rule = None
    else:
        smooth_rule = None

    ks = np.arange(count + 1, dtype=np.float32)
    mid_ks = np.arange(count, dtype=np.float32) + 0.5

    def eval_lattice(off: float, pitch: float) -> float:
        pos = np.round(off + ks * pitch).astype(np.int32)
        valid = (pos >= 0) & (pos < n)
        if int(np.sum(valid)) < count:
            return -1e18
        vpos = pos[valid]
        cut_ink = float(np.mean(smooth_char[vpos]))

        c_mids = np.clip(np.round(off + mid_ks * pitch).astype(np.int32), 0, n - 1)
        mid_floor = float(np.percentile(smooth_char[c_mids], 10))
        rule_bonus = float(np.mean(smooth_rule[vpos])) if smooth_rule is not None else 0.0
        return -cut_ink + 0.30 * mid_floor + 0.45 * rule_bonus

    best_score = -1e18
    best_off, best_pitch = a0, pitch0

    # Stage 1: Coarse lattice search
    for pitch in np.linspace(pitch0 * 0.90, pitch0 * 1.12, 45):
        off_center = mid_est - 0.5 * count * pitch
        for off in np.linspace(off_center - 0.65 * pitch, off_center + 0.65 * pitch, 53):
            sc = eval_lattice(float(off), float(pitch))
            if sc > best_score:
                best_score = sc
                best_off, best_pitch = float(off), float(pitch)

    # Stage 2: Sub-pixel refinement
    dp = max(best_pitch * 0.03, 0.3)
    do = max(best_pitch * 0.15, 2.0)
    for pitch in np.linspace(best_pitch - dp, best_pitch + dp, 21):
        for off in np.linspace(best_off - do, best_off + do, 21):
            sc = eval_lattice(float(off), float(pitch))
            if sc > best_score:
                best_score = sc
                best_off, best_pitch = float(off), float(pitch)

    cuts = np.clip(np.round(best_off + ks * best_pitch).astype(np.int32), 0, n - 1)

    # On unruled sheets (no squared paper), allow a small +/-10% internal valley micro-nudge
    if not has_rules:
        nudge_rad = max(int(round(best_pitch * 0.10)), 1)
        mean_val = max(float(np.mean(char_profile)), 1.0)
        for k in range(1, count):
            ideal = int(cuts[k])
            lo = max(int(cuts[k - 1]) + 2, ideal - nudge_rad)
            hi = min(int(cuts[k + 1]) - 2, ideal + nudge_rad)
            if lo < hi:
                positions = np.arange(lo, hi + 1)
                scores = char_profile[lo : hi + 1] + np.abs(positions - ideal) * (0.03 * mean_val)
                cuts[k] = int(positions[np.argmin(scores)])

    return cuts
