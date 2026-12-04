"""Unit tests for the `hex_perturb` 28x28 `.pbm` perturbation package."""

from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hex_perturb import BG_PIXEL, IMG_SIZE, INK_PIXEL  # noqa: E402
from hex_perturb.io_utils import (  # noqa: E402
    discover_pbm_dataset,
    load_pbm_binary,
    save_pbm_binary,
)
from hex_perturb.operators import (  # noqa: E402
    PerturbConfig,
    generate_non_valid_variation,
    generate_random_noise_matrix,
    generate_valid_perturbation,
    perturb_contour_neighbors,
)


def _make_demo_glyph() -> np.ndarray:
    """Create a synthetic 28x28 binary character ('A'-like shape) in {0, 1}."""
    mat = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    cv2.line(mat, (14, 5), (7, 22), INK_PIXEL, thickness=2)
    cv2.line(mat, (14, 5), (21, 22), INK_PIXEL, thickness=2)
    cv2.line(mat, (9, 15), (19, 15), INK_PIXEL, thickness=2)
    return mat


class TestHexPerturb(unittest.TestCase):
    def test_pbm_binary_and_ascii_roundtrip(self) -> None:
        glyph = _make_demo_glyph()
        with tempfile.TemporaryDirectory() as tmp:
            p4_path = Path(tmp) / "w1" / "A" / "r10_c00.pbm"
            p1_path = Path(tmp) / "w1" / "9" / "r08_c00.pbm"
            p4_path.parent.mkdir(parents=True, exist_ok=True)
            p1_path.parent.mkdir(parents=True, exist_ok=True)

            save_pbm_binary(p4_path, glyph, ascii_p1=False)
            save_pbm_binary(p1_path, glyph, ascii_p1=True)

            self.assertTrue(np.array_equal(load_pbm_binary(p4_path), glyph))
            self.assertTrue(np.array_equal(load_pbm_binary(p1_path), glyph))

            recs = discover_pbm_dataset(Path(tmp))
            self.assertEqual(len(recs), 2)
            self.assertEqual({r.label for r in recs}, {"A", "9"})

    def test_perturbation_modes_and_reproducibility(self) -> None:
        glyph = _make_demo_glyph()
        for mode in ("boundary", "affine", "noise", "combined"):
            cfg = PerturbConfig(mode=mode, max_neighbor_adds=10, max_contour_drops=4)
            out1 = generate_valid_perturbation(glyph, cfg, np.random.default_rng(42))
            out2 = generate_valid_perturbation(glyph, cfg, np.random.default_rng(42))
            self.assertEqual(out1.shape, (IMG_SIZE, IMG_SIZE))
            self.assertTrue(set(np.unique(out1)).issubset({BG_PIXEL, INK_PIXEL}))
            self.assertTrue(np.array_equal(out1, out2))
            self.assertGreater(int(np.sum(out1 == INK_PIXEL)), 10)

    def test_boundary_accretion_adds_only_adjacent_pixels(self) -> None:
        glyph = _make_demo_glyph()
        rng = np.random.default_rng(7)
        pert = perturb_contour_neighbors(glyph, rng, max_adds=6, max_drops=0)
        added = (pert == INK_PIXEL) & (glyph == BG_PIXEL)
        self.assertGreater(int(np.sum(added)), 0)
        # Every newly added pixel must be within Chebyshev distance <= 6 of original ink
        dilated = cv2.dilate(glyph, np.ones((13, 13), dtype=np.uint8), iterations=1)
        self.assertTrue(np.all(dilated[added] == INK_PIXEL))

    def test_negative_generators(self) -> None:
        glyph = _make_demo_glyph()
        rng = np.random.default_rng(99)
        nv = generate_non_valid_variation(glyph, rng, num_flips=100)
        self.assertEqual(int(np.sum(nv != glyph)), 100)
        rnd = generate_random_noise_matrix(rng)
        self.assertEqual(rnd.shape, (IMG_SIZE, IMG_SIZE))


if __name__ == "__main__":
    unittest.main()
