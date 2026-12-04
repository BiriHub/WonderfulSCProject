#!/usr/bin/env python3
"""
Task 1 CLI: Segment scanned hexadecimal handwriting sheets into normalized 28x28
character datasets in `.pbm` (1-bit binary) and/or `.png` (8-bit MNIST grayscale).
"""

import argparse
from pathlib import Path
import sys
from PIL import Image

# Ensure local `hex_splitter` package is importable regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hex_splitter.glyph_extractor import (  # noqa: E402
    hamming_distance_u64,
    process_sheet,
    save_pbm,
    save_png,
)
from hex_splitter.preprocessing import load_grayscale_image  # noqa: E402

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_input_images(input_path: Path) -> list[Path]:
    """Collect a single image file or all sorted scan files inside a directory."""
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    files = [
        p
        for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort()
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract normalized 28x28 handwritten hex digits (0-9, A-F) from scanned "
            "sheets using density localization, topological hole orientation, and "
            "stroke-preserving normalization."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/raw"),
        help="Input directory of scanned sheets or path to a single image (default: data/raw).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/chars"),
        help="Primary output directory (default: data/chars).",
    )
    parser.add_argument(
        "--pbm-output",
        type=Path,
        default=Path("data/chars_pbm"),
        help="Output directory for .pbm files when --format=both (default: data/chars_pbm).",
    )
    parser.add_argument(
        "--format",
        choices=("pbm", "png", "both"),
        default="both",
        help=(
            "Output file format: 'pbm' writes 1-bit .pbm into --output; "
            "'png' writes 8-bit grayscale .png into --output; "
            "'both' writes .png into --output and .pbm into --pbm-output (default: both)."
        ),
    )
    parser.add_argument(
        "--ascii-pbm",
        action="store_true",
        help="Write ASCII P1 .pbm instead of compact binary P4 .pbm.",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional directory to save oriented sheets with overlaid red/blue grid cut lines.",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=(0, 90, 180, 270),
        default=None,
        help="Force a clockwise rotation (0, 90, 180, 270). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Skip sheets whose oriented grid perceptually duplicates an earlier sheet (prevents train/test leakage).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    images = collect_input_images(args.input)
    if not images:
        print(f"Error: no supported images found in {args.input}", file=sys.stderr)
        return 1

    write_png = args.format in ("png", "both")
    write_pbm = args.format in ("pbm", "both")
    png_root = args.output
    pbm_root = args.output if args.format == "pbm" else args.pbm_output

    if write_png:
        png_root.mkdir(parents=True, exist_ok=True)
    if write_pbm:
        pbm_root.mkdir(parents=True, exist_ok=True)
    if args.debug_dir is not None:
        args.debug_dir.mkdir(parents=True, exist_ok=True)

    header = (
        f"{'Sheet':<16} | {'Rot.':>5} | {'Skew':>7} | {'Grid':>9} | {'Extracted':>9} | "
        f"{'Skipped':>7} | {'HoleCorr(0/180)':>15}"
    )
    print(header)
    print("-" * len(header))

    seen_hashes: list[tuple[str, int]] = []
    total_saved = 0

    for img_path in images:
        stem = img_path.stem
        gray = load_grayscale_image(img_path)
        result = process_sheet(
            gray,
            forced_rotation_cw=args.rotate,
            generate_debug=args.debug_dir is not None,
        )

        # Check perceptual hash against already processed sheets to detect rotated copies (e.g., hd5_rot vs hd5)
        dup_of = next(
            (prev_name for prev_name, prev_h in seen_hashes if hamming_distance_u64(result.perceptual_hash, prev_h) <= 4),
            None,
        )
        seen_hashes.append((stem, result.perceptual_hash))

        if args.debug_dir is not None and result.debug_overlay_rgb is not None:
            dbg_path = args.debug_dir / f"{stem}_grid.png"
            Image.fromarray(result.debug_overlay_rgb, mode="RGB").save(dbg_path)

        diag = result.diagnostics
        corr_str = f"{diag.corr_upright:+.2f}/{diag.corr_upside_down:+.2f}"
        skew_str = f"{diag.fine_skew_deg:+.2f}°"

        if dup_of is not None and args.deduplicate:
            print(
                f"{stem:<16} | {diag.rotation_cw:>4}° | {skew_str:>7} | 16 x {result.detected_cols:<4} | "
                f"{'SKIP-DUP':>9} | {result.skipped_empty:>7} | {corr_str:>15}  (dup of {dup_of})"
            )
            continue

        for g in result.glyphs:
            fname_base = f"r{g.row:02d}_c{g.col:02d}"
            if write_png:
                cls_dir = png_root / stem / g.label
                cls_dir.mkdir(parents=True, exist_ok=True)
                save_png(cls_dir / f"{fname_base}.png", g.gray_28)
            if write_pbm:
                cls_dir = pbm_root / stem / g.label
                cls_dir.mkdir(parents=True, exist_ok=True)
                save_pbm(cls_dir / f"{fname_base}.pbm", g.binary_28, ascii_p1=args.ascii_pbm)

        dup_note = f"  [warn: rotated copy of {dup_of}]" if dup_of is not None else ""
        print(
            f"{stem:<16} | {diag.rotation_cw:>4}° | {skew_str:>7} | 16 x {result.detected_cols:<4} | "
            f"{len(result.glyphs):>9} | {result.skipped_empty:>7} | {corr_str:>15}{dup_note}"
        )
        total_saved += len(result.glyphs)

    print("-" * len(header))
    targets = []
    if write_png:
        targets.append(f"PNG -> {png_root}")
    if write_pbm:
        targets.append(f"PBM -> {pbm_root}")
    print(f"Completed: {total_saved} normalized 28x28 glyphs extracted ({', '.join(targets)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
