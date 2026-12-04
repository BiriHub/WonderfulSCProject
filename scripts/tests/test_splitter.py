"""Unit tests for the `hex_splitter` document image analysis pipeline."""

from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hex_splitter import IMG_SIZE, NUM_CLASSES  # noqa: E402
from hex_splitter.glyph_extractor import process_sheet, save_pbm, save_png  # noqa: E402
from hex_splitter.orientation import zhang_suen_skeletonize  # noqa: E402


def _make_synthetic_sheet(cols: int = 22) -> np.ndarray:
    """Create a synthetic 16 x `cols` sheet with realistic topological holes."""
    cell = 36
    margin = 80
    w = margin * 2 + cols * cell
    h = margin * 2 + NUM_CLASSES * cell
    img = np.full((h, w), 245, dtype=np.uint8)

    for r in range(NUM_CLASSES):
        for c in range(cols):
            x0 = margin + c * cell
            y0 = margin + r * cell
            if r in (5, 8, 9, 10, 13):  # '6', '9', '0', 'A', 'D' -> 1 closed loop
                cv2.rectangle(img, (x0 + 9, y0 + 7), (x0 + 25, y0 + 28), 30, thickness=3)
            elif r in (7, 11):  # '8', 'B' -> 2 closed loops
                cv2.rectangle(img, (x0 + 9, y0 + 6), (x0 + 25, y0 + 17), 30, thickness=3)
                cv2.rectangle(img, (x0 + 9, y0 + 17), (x0 + 25, y0 + 29), 30, thickness=3)
            elif r == 0:  # '1' -> thin vertical stem
                cv2.line(img, (x0 + 18, y0 + 7), (x0 + 18, y0 + 28), 35, thickness=3)
            else:  # Open-stroke characters ('2','3','4','5','7','C','E','F')
                cv2.line(img, (x0 + 9, y0 + 8), (x0 + 25, y0 + 8), 30, thickness=3)
                cv2.line(img, (x0 + 9, y0 + 8), (x0 + 9, y0 + 28), 30, thickness=3)
                cv2.line(img, (x0 + 9, y0 + 18), (x0 + 22, y0 + 18), 30, thickness=3)

    return img


class TestHexSplitter(unittest.TestCase):
    def test_zhang_suen_preserves_ring_topology(self) -> None:
        ring = np.zeros((32, 32), dtype=np.uint8)
        cv2.circle(ring, (16, 16), 9, 1, thickness=4)
        skel = zhang_suen_skeletonize(ring) * 255
        _, hierarchy = cv2.findContours(skel, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        self.assertIsNotNone(hierarchy)
        holes = sum(1 for h in hierarchy[0] if h[3] >= 0)
        self.assertEqual(holes, 1)

    def test_all_four_rotations_and_pbm_export(self) -> None:
        sheet = _make_synthetic_sheet(cols=22)
        rotations = {
            0: sheet,
            270: cv2.rotate(sheet, cv2.ROTATE_90_CLOCKWISE),
            180: cv2.rotate(sheet, cv2.ROTATE_180),
            90: cv2.rotate(sheet, cv2.ROTATE_90_COUNTERCLOCKWISE),
        }
        for expected_cw, rotated_img in rotations.items():
            res = process_sheet(rotated_img, generate_debug=True)
            self.assertEqual(res.diagnostics.rotation_cw, expected_cw)
            self.assertEqual(res.detected_cols, 22)
            self.assertEqual(len(res.glyphs), 16 * 22)

        with tempfile.TemporaryDirectory() as tmp:
            pbm_path = Path(tmp) / "sample.pbm"
            png_path = Path(tmp) / "sample.png"
            g = res.glyphs[0]
            save_pbm(pbm_path, g.binary_28)
            save_png(png_path, g.gray_28)
            reloaded_pbm = np.array(Image.open(pbm_path).convert("L"))
            reloaded_png = np.array(Image.open(png_path).convert("L"))
            self.assertEqual(reloaded_pbm.shape, (IMG_SIZE, IMG_SIZE))
            self.assertEqual(reloaded_png.shape, (IMG_SIZE, IMG_SIZE))

    def test_fine_deskew_recovers_tilted_sheet(self) -> None:
        sheet = _make_synthetic_sheet(cols=24)
        h, w = sheet.shape
        # Tilt the sheet by -3.2 degrees (so deskew must apply ~ +3.2 deg)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -3.2, 1.0)
        tilted = cv2.warpAffine(sheet, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        res = process_sheet(tilted)
        self.assertEqual(res.diagnostics.rotation_cw, 0)
        self.assertAlmostEqual(res.diagnostics.fine_skew_deg, 3.2, delta=0.35)
        self.assertEqual(res.detected_cols, 24)
        self.assertEqual(len(res.glyphs), 16 * 24)

        # Combine 90 deg CW rotation with +2.5 deg tilt (deskew needs ~ -2.5 deg after 270 deg CW)
        rot90 = cv2.rotate(sheet, cv2.ROTATE_90_CLOCKWISE)
        rh, rw = rot90.shape
        mat2 = cv2.getRotationMatrix2D((rw * 0.5, rh * 0.5), 2.5, 1.0)
        tilted90 = cv2.warpAffine(rot90, mat2, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        res2 = process_sheet(tilted90)
        self.assertEqual(res2.diagnostics.rotation_cw, 270)
        self.assertAlmostEqual(res2.diagnostics.fine_skew_deg, -2.5, delta=0.35)
        self.assertEqual(res2.detected_cols, 24)
        self.assertEqual(len(res2.glyphs), 16 * 24)


if __name__ == "__main__":
    unittest.main()
