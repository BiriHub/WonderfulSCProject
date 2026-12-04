# PBM Character Perturbation & Augmentation (`scripts/perturb_pbm.py`)

Modular Python tool for generating synthetic perturbed `28×28` 1-bit `.pbm` variations of both **numeric (`0–9`)** and **alphabetic (`A–F`)** hexadecimal characters extracted in `data/chars_pbm/`.

Designed around 8-connected binary neighbor perturbation, topology-safe contour thinning, and continuous affine handwriting jitter on `28×28` MNIST-style `.pbm` glyphs while preserving writer-level directory structure (`<writer>/<HEX_CLASS>/*.pbm`) for leak-free neural network training.

---

## 1. Directory Structure

```text
scripts/
├── README_PERTURBATION.md          # Dedicated documentation for PBM perturbation
├── perturb_pbm.py                  # CLI entrypoint for batch PBM dataset perturbation
├── hex_perturb/
│   ├── __init__.py                 # Constants: IMG_SIZE=28, NUMERIC_CLASSES, ALPHABETIC_CLASSES
│   ├── io_utils.py                 # Binary P4 / ASCII P1 .pbm loader, writer, and dataset scanner
│   └── operators.py                # Contour-neighbor accretion/erosion, affine warp, speckle, negatives
└── tests/
    └── test_perturb.py             # Unit tests (PBM P4/P1 I/O, determinism, contour invariants)
```

---

## 2. How Perturbation Works

Each source `.pbm` file in `data/chars_pbm/<writer>/<HEX_CLASS>/*.pbm` is loaded into a `{0, 1}` matrix of size `28×28` (`1` = foreground ink, `0` = background). Four perturbation strategies (`--mode`) are supported:

### A. Contour-Neighbor Perturbation (`--mode boundary`)
Perturbs stroke contours directly on `28×28` binary glyphs:
1. **8-Connected Neighbor Accretion (`--max-neighbor-adds`, default `12`)**: selects random foreground ink pixels `(r, c)` and turns one of their 8-connected background (`0`) neighbors into ink (`1`). Because newly added pixels become eligible in subsequent steps, this emulates natural ink spread, nib pressure bumps, and rough stroke edges.
2. **Topology-Safe Contour Thinning (`--max-contour-drops`, default `6`)**: selects outer contour ink pixels (pixels adjacent to background) and turns them to `0` **only if** they still have at least 3 ink neighbors, simulating faint pencil strokes without breaking thin 1-pixel bridges.

### B. Continuous Affine Handwriting Jitter (`--mode affine`)
Applies realistic inter-writer geometric variations on `28×28` glyphs before re-binarizing at a randomized stroke-width threshold $\tau \in [0.40, 0.58]$:
- **Rotation**: random angle in `[ -max_rotation, +max_rotation ]` (default `±11°`).
- **Slant / Shear**: horizontal shear in `[ -max_shear, +max_shear ]` (default `±0.14`).
- **Scale & Shift**: isotropic scale in `[0.90, 1.10]` and translation within `±1.8 px`.
- **Class-Identity Safety**: horizontal and vertical flips are **never** applied, preventing class-inverting corruptions (`6 ↔ 9`, `2 ↔ 5`, `E ↔ 3`, `B ↔ 8`).

### C. Speckle / Bit-Flip Perturbation (`--mode noise`)
Combines contour-neighbor accretion with `0..max_speckle_flips` random `0 ↔ 1` pixel inversions across the `28×28` canvas to harden the classifier against scanner dust and residual squared-paper intersections.

### D. Combined Pipeline (`--mode combined`, Default)
Chains **Affine Handwriting Jitter $\rightarrow$ Contour-Neighbor Accretion/Thinning $\rightarrow$ Light Speckle Flips** (`0..3` px), producing diverse yet legible `.pbm` samples across all 16 classes (`0–9`, `A–F`).

### Optional Negative / Non-Digit Set (`--negative-samples K`)
For binary *valid-character vs. non-character* experiments, passing `--negative-samples K` writes `K` out-of-distribution `.pbm` matrices (`50%` heavy pixel-flip `non_valid` variations with 120 inverted pixels + `50%` Bernoulli `random_noise` matrices) into a **separate** sibling folder `<output>_negatives/` so the 16-class training folders remain uncontaminated.

---

## 3. Output Layout & Compatibility with Rust (`burn`)

Generated files preserve the exact `<writer>/<HEX_CLASS>/` hierarchy expected by `src/dataset.rs`:

```text
data/chars_pbm_perturbed/
├── hd1/
│   ├── 0/
│   │   ├── r09_c00_orig.pbm        # Present when --copy-originals is enabled
│   │   ├── r09_c00_p01.pbm         # Perturbed variation #1
│   │   └── r09_c00_p02.pbm         # Perturbed variation #2
│   ├── ...
│   └── F/
└── ...
```

Keeping perturbations grouped under their source `<writer>` (`hd1`–`hd8`) ensures zero writer leakage when training with `--split-mode writer` (*Leave-Writer-Out*).

---

## 4. Usage Examples

> Prerequisite: ensure `data/chars_pbm/` exists (generated via `scripts/split_sheets.py --format both --deduplicate`).

### 1. Generate a Complete Augmented Training Set (Originals + 2 Perturbations/Image)
Produces `3,840 × (1 + 2) = 11,520` `.pbm` images across all 16 classes (`0–9`, `A–F`) plus a visual comparison montage:

```bash
.venv/bin/python scripts/perturb_pbm.py \
  --input data/chars_pbm \
  --output data/chars_pbm_perturbed \
  --variations-per-image 2 \
  --copy-originals \
  --mode combined \
  --preview-out data/debug_grids/pbm_perturbation_preview.png \
  --seed 1234
```

### 2. Pure Neighbor-Pixel Perturbation Only (`boundary` Mode)
```bash
.venv/bin/python scripts/perturb_pbm.py \
  --input data/chars_pbm \
  --output data/chars_pbm_boundary \
  --mode boundary \
  --max-neighbor-adds 14 \
  --max-contour-drops 4 \
  --variations-per-image 3
```

### 3. Perturb Only Numeric (`0–9`) or Only Alphabetic (`A–F`) Classes
```bash
# Numeric digits 0-9 only
.venv/bin/python scripts/perturb_pbm.py --subset numeric -o data/chars_pbm_numeric

# Alphabetic hex letters A-F only
.venv/bin/python scripts/perturb_pbm.py --subset alphabetic -o data/chars_pbm_alpha

# Specific confused classes only (e.g., 0, D, 8, B)
.venv/bin/python scripts/perturb_pbm.py --classes 0,D,8,B -n 4 -o data/chars_pbm_hard
```

### 4. Also Generate Non-Valid & Random Noise Samples
```bash
.venv/bin/python scripts/perturb_pbm.py \
  --input data/chars_pbm \
  --output data/chars_pbm_perturbed \
  --negative-samples 500
```
Writes valid perturbed classes to `data/chars_pbm_perturbed/` and negative samples to `data/chars_pbm_perturbed_negatives/{non_valid,random_noise}/`.

### 5. Train the Rust CNN (`burn`) Directly on the Perturbed PBM Dataset
```bash
cargo run --release --bin train -- \
  --data-dir data/chars_pbm_perturbed \
  --artifacts-dir artifacts \
  --split-mode writer \
  --epochs 40 \
  --no-augment
```
*(Tip: pass `--no-augment` in Rust when benchmarking offline Python PBM perturbations alone, or omit `--no-augment` to stack online + offline augmentation.)*

---

## 5. CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i, --input` | `data/chars_pbm` | Source directory with `<writer>/<HEX>/*.pbm` images. |
| `-o, --output` | `data/chars_pbm_perturbed` | Destination directory for perturbed `.pbm` files. |
| `-n, --variations-per-image` | `2` | Number of perturbed variations created per input glyph. |
| `--copy-originals` | `false` | Copy unperturbed source `.pbm` files (`*_orig.pbm`) into `--output`. |
| `--mode` | `combined` | Perturbation mode: `combined`, `boundary`, `affine`, or `noise`. |
| `--subset` | `all` | Filter classes: `all` (`0–9, A–F`), `numeric` (`0–9`), or `alphabetic` (`A–F`). |
| `--classes` | `None` | Comma-separated class list (e.g., `0,8,A,B`), overriding `--subset`. |
| `--writers` | `None` | Comma-separated writer filter (e.g., `hd1,hd2,hd4`). |
| `--max-neighbor-adds` | `12` | Max 8-connected background neighbors turned to ink per glyph. |
| `--max-contour-drops` | `6` | Max outer contour ink pixels dropped to background per glyph. |
| `--max-speckle-flips` | `3` | Max random `0 ↔ 1` pixel flips across the `28×28` image. |
| `--max-rotation` | `11.0` | Max affine rotation angle in degrees (`±deg`). |
| `--max-shear` | `0.14` | Max horizontal shear/slant factor (`±shear`). |
| `--negative-samples` | `0` | Generate `K` negative/non-digit samples in `<output>_negatives/`. |
| `--ascii-pbm` | `false` | Save ASCII `P1` `.pbm` instead of compact binary `P4` (`121 B`). |
| `--preview-out` | `None` | Optional PNG path showing original vs. perturbed samples per class. |
| `--seed` | `1234` | Deterministic PRNG seed for reproducible dataset generation. |

---

## 6. Running Unit Tests

```bash
.venv/bin/python -m unittest discover -s scripts/tests -p "test_perturb.py" -v
```
