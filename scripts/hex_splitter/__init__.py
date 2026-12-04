"""
Modular document image analysis package for extracting and normalizing
handwritten hexadecimal digits (0-9, A-F) from scanned course sheets.
"""

import numpy as np

# Standard MNIST-compatible output resolution (28x28 pixels).
IMG_SIZE: int = 28

# Inner bounding box size preserving aspect ratio (4px margin per side).
GLYPH_BOX_SIZE: int = 20

# Total hexadecimal character classes (0-9, A-F).
NUM_CLASSES: int = 16

# Canonical class order (indices 0..15).
HEX_CLASSES: tuple[str, ...] = (
    "0", "1", "2", "3", "4", "5", "6", "7",
    "8", "9", "A", "B", "C", "D", "E", "F",
)

# Physical top-to-bottom row order on TU Berlin course sheets.
# Critical invariant: digit '0' is on row index 9 (after '9' and before 'A').
SHEET_ROW_ORDER: tuple[str, ...] = (
    "1", "2", "3", "4", "5", "6", "7", "8",
    "9", "0", "A", "B", "C", "D", "E", "F",
)

# Expected topological Betti-1 number (enclosed holes / loops) per row in upright (0 deg) order:
#   Row  0 ('1'): 0      Row  8 ('9'): 1
#   Row  1 ('2'): 0      Row  9 ('0'): 1
#   Row  2 ('3'): 0      Row 10 ('A'): 1
#   Row  3 ('4'): 0.2    Row 11 ('B'): 2
#   Row  4 ('5'): 0      Row 12 ('C'): 0
#   Row  5 ('6'): 1      Row 13 ('D'): 1
#   Row  6 ('7'): 0      Row 14 ('E'): 0
#   Row  7 ('8'): 2      Row 15 ('F'): 0
EXPECTED_ROW_HOLES: np.ndarray = np.array(
    [0.0, 0.0, 0.0, 0.2, 0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.0],
    dtype=np.float32,
)

__all__ = [
    "IMG_SIZE",
    "GLYPH_BOX_SIZE",
    "NUM_CLASSES",
    "HEX_CLASSES",
    "SHEET_ROW_ORDER",
    "EXPECTED_ROW_HOLES",
]
