#!/usr/bin/env python3
"""
CLI tool to generate perturbed 28x28 `.pbm` character datasets from `data/chars_pbm`
across all numeric (0-9) and alphabetic (A-F) hexadecimal classes.
"""

import argparse
from pathlib import Path
import sys
from PIL import Image
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from hex_perturb import ALPHABETIC_CLASSES, HEX_CLASSES, NUMERIC_CLASSES  # noqa: E402
from hex_perturb.io_utils import discover_pbm_dataset, save_pbm_binary  # noqa: E402
from hex_perturb.operators import (  # noqa: E402
    PerturbConfig,
    generate_non_valid_variation,
    generate_random_noise_matrix,
    generate_valid_perturbation,
)


def resolve_target_classes(subset: str, explicit_classes: str | None) -> set[str]:
    """Resolve which hexadecimal classes to perturb."""
    if explicit_classes:
        chosen = {c.strip().upper() for c in explicit_classes.split(",") if c.strip()}
        invalid = chosen - set(HEX_CLASSES)
        if invalid:
            raise ValueError(f"Unsupported hex classes: {sorted(invalid)} (valid: 0-9, A-F)")
        return chosen
    if subset == "numeric":
        return set(NUMERIC_CLASSES)
    if subset == "alphabetic":
        return set(ALPHABETIC_CLASSES)
    return set(HEX_CLASSES)


def save_preview_montage(
    preview_path: Path,
    pairs: list[tuple[str, np.ndarray, list[np.ndarray]]],
) -> None:
    """
    Render a visual comparison grid showing one original glyph followed by its
    generated perturbations for up to 16 classes (upscaled 2x for readability).
    """
    if not pairs:
        return
    rows_img = []
    pad = 2
    for _, orig, vars_list in pairs:
        tiles = [orig] + vars_list
        padded_tiles = [
            np.pad(t * 255, pad_width=pad, mode="constant", constant_values=60)
            for t in tiles
        ]
        rows_img.append(np.hstack(padded_tiles))

    grid = np.vstack(rows_img).astype(np.uint8)
    upscaled = Image.fromarray(grid, mode="L").resize(
        (grid.shape[1] * 2, grid.shape[0] * 2), resample=Image.NEAREST
    )
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    upscaled.save(preview_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate perturbed 28x28 1-bit .pbm variations of numeric (0-9) and "
            "alphabetic (A-F) characters from data/chars_pbm."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/chars_pbm"),
        help="Input directory containing clean .pbm glyphs (<writer>/<HEX>/*.pbm).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/chars_pbm_perturbed"),
        help="Output directory for the perturbed .pbm dataset (default: data/chars_pbm_perturbed).",
    )
    parser.add_argument(
        "-n",
        "--variations-per-image",
        type=int,
        default=2,
        help="Number of perturbed .pbm variations generated per source image (default: 2).",
    )
    parser.add_argument(
        "--copy-originals",
        action="store_true",
        help="Also copy each original unperturbed .pbm into --output for a unified training folder.",
    )
    parser.add_argument(
        "--mode",
        choices=("combined", "boundary", "affine", "noise"),
        default="combined",
        help=(
            "Perturbation strategy: 'boundary' (8-neighbor accretion/erosion), "
            "'affine' (rotation/slant/scale/shift), 'noise' (boundary + pixel flips), "
            "or 'combined' (all three, default)."
        ),
    )
    parser.add_argument(
        "--subset",
        choices=("all", "numeric", "alphabetic"),
        default="all",
        help="Character subset to perturb: 'all' (0-9, A-F), 'numeric' (0-9), or 'alphabetic' (A-F).",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Optional comma-separated list of specific classes (e.g., '0,8,A,B,D'). Overrides --subset.",
    )
    parser.add_argument(
        "--writers",
        type=str,
        default=None,
        help="Optional comma-separated list of writer folders to include (e.g., 'hd1,hd2,hd3').",
    )
    parser.add_argument(
        "--max-neighbor-adds",
        type=int,
        default=12,
        help="Max 8-connected background neighbors turned into ink per glyph (default: 12).",
    )
    parser.add_argument(
        "--max-contour-drops",
        type=int,
        default=6,
        help="Max outer contour ink pixels dropped to background per glyph (default: 6).",
    )
    parser.add_argument(
        "--max-speckle-flips",
        type=int,
        default=3,
        help="Max random salt-and-pepper pixel flips across the 28x28 canvas (default: 3).",
    )
    parser.add_argument(
        "--max-rotation",
        type=float,
        default=11.0,
        help="Max rotation angle in degrees for affine perturbation (default: 11.0).",
    )
    parser.add_argument(
        "--max-shear",
        type=float,
        default=0.14,
        help="Max horizontal slant/shear factor for affine perturbation (default: 0.14).",
    )
    parser.add_argument(
        "--negative-samples",
        type=int,
        default=0,
        help=(
            "Optional count of negative/non-digit .pbm samples (50%% heavy pixel-flip "
            "non-valid variations + 50%% Bernoulli random noise) saved separately in <output>_negatives/."
        ),
    )
    parser.add_argument(
        "--ascii-pbm",
        action="store_true",
        help="Save ASCII P1 .pbm instead of compact binary P4 .pbm.",
    )
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=None,
        help="Optional path to save a PNG montage comparing original vs perturbed glyphs per class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Deterministic random seed for reproducibility (default: 1234).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.variations_per_image < 1:
        print("Error: --variations-per-image must be >= 1.", file=sys.stderr)
        return 1

    target_classes = resolve_target_classes(args.subset, args.classes)
    target_writers = (
        {w.strip() for w in args.writers.split(",") if w.strip()} if args.writers else None
    )

    records = discover_pbm_dataset(
        args.input,
        allowed_classes=target_classes,
        allowed_writers=target_writers,
    )
    if not records:
        print(f"Error: no matching 28x28 .pbm files found in {args.input}", file=sys.stderr)
        return 1

    cfg = PerturbConfig(
        mode=args.mode,
        max_neighbor_adds=args.max_neighbor_adds,
        max_contour_drops=args.max_contour_drops,
        max_speckle_flips=args.max_speckle_flips,
        max_rotation_deg=args.max_rotation,
        max_shear=args.max_shear,
    )
    rng = np.random.default_rng(args.seed)

    per_class_source: dict[str, int] = {c: 0 for c in sorted(target_classes)}
    per_class_written: dict[str, int] = {c: 0 for c in sorted(target_classes)}
    preview_samples: dict[str, tuple[str, np.ndarray, list[np.ndarray]]] = {}

    total_originals_copied = 0
    total_perturbed = 0

    for rec in records:
        per_class_source[rec.label] += 1
        out_dir = args.output / rec.writer / rec.label
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.copy_originals:
            save_pbm_binary(out_dir / f"{rec.stem}_orig.pbm", rec.matrix, ascii_p1=args.ascii_pbm)
            total_originals_copied += 1
            per_class_written[rec.label] += 1

        generated_for_rec: list[np.ndarray] = []
        for v_idx in range(args.variations_per_image):
            pert = generate_valid_perturbation(rec.matrix, cfg, rng)
            out_name = f"{rec.stem}_p{v_idx + 1:02d}.pbm"
            save_pbm_binary(out_dir / out_name, pert, ascii_p1=args.ascii_pbm)
            generated_for_rec.append(pert)
            total_perturbed += 1
            per_class_written[rec.label] += 1

        if rec.label not in preview_samples:
            preview_samples[rec.label] = (rec.label, rec.matrix, generated_for_rec[:5])

    neg_dir = None
    if args.negative_samples > 0:
        neg_dir = args.output.parent / f"{args.output.name}_negatives"
        non_valid_dir = neg_dir / "non_valid"
        random_dir = neg_dir / "random_noise"
        non_valid_dir.mkdir(parents=True, exist_ok=True)
        random_dir.mkdir(parents=True, exist_ok=True)

        n_non_valid = args.negative_samples // 2
        n_random = args.negative_samples - n_non_valid

        for i in range(n_non_valid):
            src = records[int(rng.integers(0, len(records)))]
            nv = generate_non_valid_variation(src.matrix, rng, num_flips=120)
            save_pbm_binary(non_valid_dir / f"nv_{i:04d}.pbm", nv, ascii_p1=args.ascii_pbm)
        for i in range(n_random):
            rnd = generate_random_noise_matrix(rng)
            save_pbm_binary(random_dir / f"rnd_{i:04d}.pbm", rnd, ascii_p1=args.ascii_pbm)

    if args.preview_out is not None:
        ordered_pairs = [preview_samples[c] for c in HEX_CLASSES if c in preview_samples]
        save_preview_montage(args.preview_out, ordered_pairs)

    print(f"{'Class':<6} | {'Type':<10} | {'Source PBM':>10} | {'Output PBM':>10}")
    print("-" * 46)
    for cls in [c for c in HEX_CLASSES if c in per_class_source]:
        kind = "Numeric" if cls in NUMERIC_CLASSES else "Alphabetic"
        print(
            f"  {cls:<4} | {kind:<10} | {per_class_source[cls]:>10} | {per_class_written[cls]:>10}"
        )
    print("-" * 46)
    print(
        f"Mode: {args.mode} | Seed: {args.seed} | Perturbed: {total_perturbed} "
        f"| Originals copied: {total_originals_copied} -> {args.output}"
    )
    if neg_dir is not None:
        print(f"Negative/non-digit samples: {args.negative_samples} -> {neg_dir}")
    if args.preview_out is not None:
        print(f"Preview montage saved to: {args.preview_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
