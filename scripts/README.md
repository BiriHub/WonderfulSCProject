# Handwritten Hex Digit Sheet Splitter (`scripts/`)

Modular Python computer-vision pipeline for **Exercise 08 – Task 1** (*Scientific Computing*, TU Berlin / ZIB).  
It locates, auto-orients, segments, and normalizes handwritten hexadecimal digit sheets (`0–9`, `A–F`) into `28×28` MNIST-compatible `.pbm` (1-bit binary) and/or `.png` (8-bit grayscale) character datasets ready for training in Rust (`burn`).

---

## 1. Directory Structure

```text
scripts/
├── README.md                       # This documentation
├── split_sheets.py                 # CLI entrypoint for batch or single-sheet splitting
├── hex_splitter/
│   ├── __init__.py                 # Constants: IMG_SIZE=28, SHEET_ROW_ORDER, EXPECTED_ROW_HOLES
│   ├── preprocessing.py            # Proxy downscaling, local background subtraction, grid-line removal
│   ├── grid_locator.py             # Connected-component filtering & 2-stage density / span-coverage localization
│   ├── orientation.py              # Axis alignment (16xN vs Nx16) & topological Betti-1 orientation (0° vs 180°)
│   ├── segmentation.py             # Sub-pixel parabolic autocorrelation column estimation & valley-seeking cuts
│   └── glyph_extractor.py          # Stroke-preserving 28x28 extraction, center-of-mass alignment, PBM/PNG export, aHash
└── tests/
    └── test_splitter.py            # Unit tests (Zhang-Suen topology preservation, 4-way rotation, PBM/PNG I/O)
```

---

## 2. How the Pipeline Works

High-resolution scans (`~5000×7000 px`, ~35 MP) vary widely across students: arbitrary `0°/90°/180°/270°` rotations, corporate headers and footers (`brose` logo in `hd6`), solid black corner markers (Scribzee in `hd1`/`hd4`), faint pencil strokes (`hd3`), heavy markers (`hd2`), tiny writing inside dark squared paper (`hd8`), and variable column counts.

To stay both fast and robust, layout analysis runs on a downscaled proxy (`max_side = 1800 px`), while final character extraction operates on the **original full-resolution scan**.

### Stage 1 — Illumination Normalization & Grid Localization (`preprocessing.py`, `grid_locator.py`)
1. **Local background subtraction**: computes a positive ink map $I_{\text{ink}} = \max(0, G_\sigma(I) - I)$ using a wide Gaussian blur, eliminating scanner shadows and normalizing faint pencil (`hd3`) against dark marker (`hd2`).
2. **Grid-line suppression**: removes continuous horizontal and vertical squared-paper/table rules via $O(WH)$ sliding-window occupancy (`boxFilter` with `±1 px` tilt tolerance).
3. **Character-blob filtering**: extracts 8-connected components and discards scanner border noise (`0.8%` margin), oversized logos, residual long lines (`aspect >= 9`), and solid corner calibration squares (`aspect < 2` and `solidity >= 0.80`).
4. **Two-stage density & orthogonal span-coverage clustering**:
   - *Pass 1* finds the densest contiguous 1D bands along $X$ and $Y$, isolating the main grid from distant student names/IDs and footers.
   - *Pass 2* checks orthogonal bin coverage (`>= 55%` of bins occupied per row/column). Genuine `16 × N` rows span the full width of the table, whereas adjacent sparse printed headers (`Datum/Date | Proj.-Nr.` in `hd6`) or nearby signatures (`hd7`) are cleanly stripped.

### Stage 2 — Grid Axis Alignment & Sub-Degree Deskewing (`orientation.py`)
- **Axis orientation (`16 × N` vs `N × 16`)**: uses the localized grid bounding-box aspect ratio when unambiguous (`max/min > 1.18`), rotating vertical `N × 16` grids `270°` CW (`90°` CCW). For near-square grids (`16–18` columns), evaluates both `0°` and `270°` candidates and picks the orientation maximizing 16-row valley sharpness and topological hole modulation.
- **Fine sub-degree deskewing (`±6.0°`)**: even small scan tilts (such as `hd3.png` at `-0.71°` or `hd1.png` at `+0.37°`) cause axis-aligned horizontal cuts to drift across neighboring rows (~40 px at full resolution) and clip top/bottom strokes like `'F'` or `'E'`. Before counting row holes or cutting cells, `estimate_fine_skew_deg` sweeps angles in `[-6.0°, +6.0°]` on a `<=640 px` grid crop (`0.25°` coarse step, `0.04°` fine step) and maximizes the sum of squared 1D projection derivatives along $X$ and $Y$, locking both paper rules and handwritten rows strictly horizontal/vertical. The full-resolution sheet is then deskewed once via bicubic affine warping with replicated border padding.

### Stage 3 — Reading Direction (`0°` vs `180°`) via Topological Holes (`orientation.py`)
On TU Berlin sheets, the 16 physical rows follow the exact order:

```text
Row index:   0   1   2   3    4   5   6   7   8   9  10  11  12  13  14  15
Character:   1   2   3   4    5   6   7   8   9   0   A   B   C   D   E   F
Betti-1 b1:  0   0   0  0.2   0   1   0   2   1   1   1   2   0   1   0   0
```

Because digits with closed loops (`6, 8, 9, 0, A, B, D`) are concentrated asymmetrically in the lower half (mean row index $\approx 9.15$ upright vs $\approx 5.85$ upside-down), the topological hole profile is an accurate, stroke-density-independent discriminator:

1. **Stroke-adaptive morphological closing**: estimates median stroke half-width via Euclidean Distance Transform (`cv2.distanceTransform`). Applies a `3×3` elliptical closing **only** when strokes are thin (`radius < 2.2 px`, e.g., `hd3`/`hd8`) to heal 1–2 px pen/pencil breaks without collapsing loops in thick-marker sheets (`hd2`).
2. **Homotopic Zhang-Suen skeletonization**: vectorised thinning reduces strokes to 1-pixel skeletons while preserving Euler characteristic ($\chi = \beta_0 - \beta_1$).
3. **Hierarchical hole counting**: extracts enclosed interior contours via `cv2.RETR_CCOMP` (`parent >= 0`) and aggregates the 16-element hole vector $\mathbf{h}$.
4. **Template correlation**: compares cosine similarity $\cos(\hat{\mathbf{h}}, \hat{\mathbf{e}}_{\text{upright}})$ against $\cos(\hat{\mathbf{h}}, \hat{\mathbf{e}}_{\text{reversed}})$. If reversed correlation is higher, rotates `180°`. (An ink-density tie-breaker is used only if fewer than 8 total loops are detected.)

### Stage 4 — Adaptive Periodic Segmentation & Original Glyph Extraction (`segmentation.py`, `glyph_extractor.py`)
1. **Column count estimation**: computes the normalized autocorrelation of the vertical ink projection within `[0.65 * row_h, 1.35 * row_h]` and applies parabolic sub-pixel peak interpolation (no hardcoded 30-column assumption).
2. **Periodic lattice fitting (`fit_periodic_grid_cuts`)**: fits a uniform periodic lattice `offset + k * pitch` over a slightly expanded window (`±0.9` cells) using a two-stage coarse-to-fine search that simultaneously minimizes character ink on cut lines, verifies real character ink inside edge cell centers, and rewards alignment with squared-paper grid rules (`rules_only = max(0, raw_ink - clean_ink)`). On unruled/blank sheets, internal boundaries receive a bounded `±10%` valley micro-nudge.
3. **Stroke-preserving extraction from original image**: morphological closing and skeletonization are **never** used to produce the output glyphs. Instead, the deskewed full-resolution grid ROI undergoes local background subtraction and 4-cell directional baseline subtraction so squared-paper lines disappear while crossing character strokes remain intact.
4. **MNIST-style `28×28` normalization**: trims only `3%` cell border (safe against clipping edge strokes since periodic cuts already sit on the grid lines), discards empty/dust cells, rescales proportionally into a `20×20` box, stretches dynamic range to `[0, 255]`, and aligns the ink center of mass (`cv2.moments`) to `(13.5, 13.5)` on a `28×28` black canvas.
5. **Dual export & duplicate detection**:
   - `.pbm` (1-bit binary via clamped Otsu threshold): compact binary `P4` (`121 B`/glyph) by default, or ASCII `P1` with `--ascii-pbm`.
   - `.png` (8-bit grayscale): preserves anti-aliased stroke edges for CNN training.
   - A 64-bit average perceptual hash (`aHash`) of the oriented grid detects rotated copies of the same sheet (e.g., `hd5_rot` vs `hd5`, `hd6_rot` vs `hd6`) to prevent train/test leakage when `--deduplicate` is enabled.

---

## 3. Output Dataset Contract

Files follow the layout expected by the Rust `burn` training pipeline (`src/dataset.rs`, which loads `.png`, `.pbm`, and `.pgm`):

```text
<output_dir>/<sheet_stem>/<HEX_LABEL>/r<RR>_c<CC>.<ext>
```

Example:
- `data/chars/hd1/A/r10_c04.png` (8-bit grayscale, `28×28`, white ink `255` on black background `0`)
- `data/chars_pbm/hd1/A/r10_c04.pbm` (1-bit Netpbm `P4`, `28×28`, white ink on black background)

---

## 4. Installation

From the repository root (Python 3.10+):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or with `uv`:

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Dependencies (`requirements.txt`): `opencv-python-headless`, `numpy`, `Pillow`.

---

## 5. Usage

### Common Commands

Generate **both** `.png` (`data/chars`) and `.pbm` (`data/chars_pbm`), skip rotated duplicates, and save visual debug overlays:

```bash
.venv/bin/python scripts/split_sheets.py \
  --input data/raw \
  --output data/chars \
  --pbm-output data/chars_pbm \
  --format both \
  --deduplicate \
  --debug-dir data/debug_grids
```

Generate **only `.pbm`** files (binary `P4`):

```bash
.venv/bin/python scripts/split_sheets.py \
  --input data/raw \
  --output data/chars_pbm \
  --format pbm \
  --deduplicate
```

Generate **ASCII `P1` `.pbm`** files (human-readable `0`/`1` matrix):

```bash
.venv/bin/python scripts/split_sheets.py \
  --input data/raw/hd1.png \
  --output data/chars_pbm \
  --format pbm \
  --ascii-pbm
```

Force a specific clockwise rotation on an unusual scan:

```bash
.venv/bin/python scripts/split_sheets.py \
  --input path/to/sheet.png \
  --output data/chars \
  --format png \
  --rotate 90
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i, --input` | `data/raw` | Directory of raw scans or path to a single image (`.png`, `.jpg`, `.bmp`, `.tif`). |
| `-o, --output` | `data/chars` | Primary output directory (PNG root for `png`/`both`, PBM root for `pbm`). |
| `--pbm-output` | `data/chars_pbm` | Secondary directory for `.pbm` glyphs when `--format both`. |
| `--format` | `both` | Output format: `pbm`, `png`, or `both`. |
| `--ascii-pbm` | `false` | Export ASCII `P1` `.pbm` instead of compact binary `P4`. |
| `--debug-dir` | `None` | Save oriented proxy images overlaid with red (row) and blue (column) cut lines. |
| `--rotate` | `None` | Override auto-orientation with a fixed clockwise rotation (`0`, `90`, `180`, `270`). |
| `--deduplicate` | `false` | Skip sheets whose oriented grid perceptually matches an earlier sheet (`aHash` Hamming distance `<= 4`). |

---

## 6. Running Unit Tests

```bash
.venv/bin/python -m unittest discover -s scripts/tests -v
```

Verifies:
- Homotopic topology preservation of `zhang_suen_skeletonize` on closed rings.
- Exact 4-way (`0°/90°/180°/270°`) auto-orientation and column detection on synthetic sheets.
- Lossless `.pbm` and `.png` `28×28` save/reload round-trip.

---

## 7. Verified Results on `data/raw/`

Tested across all 10 provided scans (`hd1`–`hd8`, `hd5_rot`, `hd6_rot`) and all 4 synthetic rotations (`40/40` exact orientation + `16×30` grid match):

```text
Sheet            |  Rot. |    Skew |      Grid | Extracted | Skipped | HoleCorr(0/180)
--------------------------------------------------------------------------------------
hd1              |    0° |  -0.37° | 16 x 30   |       480 |       0 |     +0.96/+0.39
hd2              |    0° |  +0.00° | 16 x 30   |       480 |       0 |     +0.75/+0.15
hd3              |    0° |  +0.71° | 16 x 30   |       480 |       0 |     +0.86/+0.44
hd4              |    0° |  +0.00° | 16 x 30   |       480 |       0 |     +0.97/+0.47
hd5              |    0° |  +0.00° | 16 x 30   |       480 |       0 |     +0.99/+0.49
hd5_rot          |   90° |  +0.00° | 16 x 30   |  SKIP-DUP |       0 |     +0.49/+0.99  (dup of hd5)
hd6              |    0° |  +0.00° | 16 x 30   |       480 |       0 |     +0.97/+0.39
hd6_rot          |  180° |  +0.00° | 16 x 30   |  SKIP-DUP |       0 |     +0.39/+0.97  (dup of hd6)
hd7              |    0° |  -0.25° | 16 x 30   |       480 |       0 |     +0.97/+0.42
hd8              |    0° |  +0.00° | 16 x 30   |       480 |       0 |     +0.76/+0.12
--------------------------------------------------------------------------------------
Completed: 3840 normalized 28x28 glyphs extracted (PNG -> data/chars, PBM -> data/chars_pbm).
```
