"""
I/O utilities for loading and saving 28x28 1-bit `.pbm` character matrices
and traversing `<root>/<writer>/<HEX_CLASS>/*.pbm` datasets.
"""

from dataclasses import dataclass
from pathlib import Path
from PIL import Image
import numpy as np

from . import BG_PIXEL, HEX_CLASSES, IMG_SIZE, INK_PIXEL


@dataclass(frozen=True)
class PbmRecord:
    """Metadata and binary {0, 1} pixel matrix for a single `.pbm` glyph."""

    path: Path
    writer: str
    label: str
    stem: str
    matrix: np.ndarray  # uint8 (28, 28) with 0 = background, 1 = foreground ink


def load_pbm_binary(path: Path) -> np.ndarray:
    """
    Load a `.pbm` file as a {0, 1} uint8 matrix of shape (H, W),
    where 1 represents foreground ink (255 in MNIST polarity) and 0 background.
    """
    with Image.open(path) as img:
        gray = np.array(img.convert("L"), dtype=np.uint8)
    return np.where(gray > 127, INK_PIXEL, BG_PIXEL).astype(np.uint8)


def save_pbm_binary(path: Path, matrix_01: np.ndarray, ascii_p1: bool = False) -> None:
    """
    Save a {0, 1} uint8 matrix (1 = white ink, 0 = black background) as `.pbm`.
    Writes compact binary P4 (121 bytes for 28x28) by default, or ASCII P1 if requested.
    """
    h, w = matrix_01.shape
    if ascii_p1:
        # Netpbm P1 convention: '0' = white (255, ink), '1' = black (0, background)
        bits = np.where(matrix_01 == INK_PIXEL, "0", "1")
        lines = ["P1", f"{w} {h}"]
        lines.extend(" ".join(row) for row in bits)
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
    else:
        gray_255 = np.where(matrix_01 == INK_PIXEL, 255, 0).astype(np.uint8)
        Image.fromarray(gray_255, mode="L").convert("1").save(path, format="PPM")


def discover_pbm_dataset(
    input_root: Path,
    allowed_classes: set[str] | None = None,
    allowed_writers: set[str] | None = None,
) -> list[PbmRecord]:
    """
    Scan `<input_root>/<writer>/<HEX_CLASS>/*.pbm` and load all valid 28x28 glyphs
    across numeric ('0'-'9') and alphabetic ('A'-'F') classes.
    """
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input PBM dataset directory not found: {input_root}")

    valid_classes = allowed_classes if allowed_classes is not None else set(HEX_CLASSES)
    records: list[PbmRecord] = []

    for writer_dir in sorted(p for p in input_root.iterdir() if p.is_dir()):
        writer = writer_dir.name
        if allowed_writers is not None and writer not in allowed_writers:
            continue

        for class_dir in sorted(p for p in writer_dir.iterdir() if p.is_dir()):
            label = class_dir.name.upper()
            if label not in valid_classes:
                continue

            for pbm_path in sorted(class_dir.glob("*.pbm")):
                mat = load_pbm_binary(pbm_path)
                if mat.shape != (IMG_SIZE, IMG_SIZE):
                    continue
                records.append(
                    PbmRecord(
                        path=pbm_path,
                        writer=writer,
                        label=label,
                        stem=pbm_path.stem,
                        matrix=mat,
                    )
                )

    return records
