"""
Modular perturbation and data-augmentation package for 28x28 1-bit `.pbm`
handwritten hexadecimal characters (numeric 0-9 and alphabetic A-F).

Inspired by 8-connected neighbor-pixel handwriting perturbation and extended
with topology-safe contour erosion, affine handwriting jitter, and speckle noise.
"""

IMG_SIZE: int = 28
BG_PIXEL: int = 0
INK_PIXEL: int = 1

NUMERIC_CLASSES: tuple[str, ...] = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")
ALPHABETIC_CLASSES: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
HEX_CLASSES: tuple[str, ...] = NUMERIC_CLASSES + ALPHABETIC_CLASSES

__all__ = [
    "IMG_SIZE",
    "BG_PIXEL",
    "INK_PIXEL",
    "NUMERIC_CLASSES",
    "ALPHABETIC_CLASSES",
    "HEX_CLASSES",
]
