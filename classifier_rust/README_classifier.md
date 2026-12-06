# Handwritten character recognition (Rust + Burn)

Recognises handwritten digits and letters **0–9 and A–F** (16 classes) with a convolutional neural network written in Rust with the [Burn](https://burn.dev) deep-learning framework.

The project contains two programs:

| Program | What it does | Command |
|---|---|---|
| Training | Trains the network on EMNIST and saves it | `cargo run --release` |
| Recognition | Loads the trained network and recognises one image or a whole folder | `cargo run --release --bin recognize -- <path>` |

---

## 1. Requirements

- **Rust**, a recent stable version (the project uses edition 2024, so Rust 1.85 or newer). Install it with [rustup](https://rustup.rs), or update an existing installation:
  ```
  rustup update
  ```
- About **600 MB of disk space** for the EMNIST files and the build.
- No GPU needed: training runs on the CPU.

## 2. Get the data

### EMNIST (required for training)

1. Download `gzip.zip` from the [EMNIST page at NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset), under "Binary format as the original MNIST dataset" (about 535 MB).
2. Unzip it and put these four files in a folder called `emnist/` **in the project root** (next to `Cargo.toml`, not inside `src/`):
   ```
   emnist/emnist-balanced-train-images-idx3-ubyte.gz
   emnist/emnist-balanced-train-labels-idx1-ubyte.gz
   emnist/emnist-balanced-test-images-idx3-ubyte.gz
   emnist/emnist-balanced-test-labels-idx1-ubyte.gz
   ```
   The other files in the zip are not needed.

### Your own character crops (optional, for testing)

The network is trained on EMNIST only. Your own crops, produced by the splitter (`segment.py`), are used to test it on real handwriting. They go in a folder with one sub-folder per scan:

```
crops/hd1/r00_c00.png
crops/hd1/r00_c01.png
...
crops/hd2/...
```

The file names tell the program the correct character: the row `rRR` is the character on the sheet (r00 = 1, …, r08 = 9, r09 = 0, r10 = A, …, r15 = F). Each scan must be upright and have 16 rows.

## 3. Build

From the project root:

```
cargo build --release
```

The first build downloads and compiles the dependencies and takes several minutes. Always use `--release`: the debug build is many times slower.

> **If the build fails inside `burn-train`** with an error like "`RefCell<…>` cannot be shared between threads safely": a recent release of the dependency `systemstat` broke burn-train. Fix it once with
> ```
> cargo update -p systemstat --precise 0.2.7
> ```
> and build again.

## 4. Train

```
cargo run --release
```

This trains on the 38,400 EMNIST training images of the 16 classes (2,400 per character) and measures accuracy after every epoch on the EMNIST test set (6,400 images).

The settings are in the configuration line in `src/main.rs`, for example:

```rust
let config = TrainingConfig::new(ModelConfig::new(NUM_CLASSES, 128), AdamConfig::new())
    .with_learning_rate(1e-3)
    .with_num_epochs(10);
```

Available settings: `with_num_epochs(n)` (default 10), `with_batch_size(n)` (default 64), `with_learning_rate(x)` (default 1e-4). The model must always be built with `NUM_CLASSES` (16) outputs.

### Output

Training prints its progress and, at the end, a summary with accuracy and loss for every epoch. The trained network is saved in `artifacts/`:

```
artifacts/config.json    model and training settings
artifacts/model.bpk      learned weights
```

Running training again overwrites them.

## 5. Recognise

### One image

```
cargo run --release --bin recognize -- crops/hd2/r10_c03.png
```

```
crops/hd2/r10_c03.png: 'A' (98.7%)
  top 3: A 98.7%, 4 1.0%, B 0.2%
```

Any crop of a single character works (PNG, JPG or BMP): dark ink on a light background, any size. The program inverts, centres and resizes it the same way the training data was prepared.

### A whole folder

```
cargo run --release --bin recognize -- crops/
cargo run --release --bin recognize -- crops/hd2 report_hd2.html
```

The folder is searched recursively. When the file names follow the splitter's `rRR_cCC.png` pattern, the program knows the correct answers and prints:

- the accuracy per sub-folder (scan) and in total,
- a confusion matrix (rows: true character, columns: predicted; mistakes in red),
- the most frequent mistakes.

It also writes an **HTML report** (default `report.html`), a single file you open in any browser. It shows a summary, the confusion matrix as a heat map, and one tile per image with the original crop, the 28×28 image the network saw, the prediction and its confidence. Wrong answers are marked red, and the **"Only mistakes"** button hides the correct ones.

> **Note:** the folder should contain only character crops. The splitter's `--debug` option also writes `debug.jpg` and `contact.png` into each scan folder. Recognition would classify those too, so remove them or run the splitter without `--debug`.

The model is always loaded from `artifacts/`, so train first.

## 6. Testing on your own handwriting

The accuracy printed during training is measured on EMNIST. Your scans come from different writers, pens and a scanner, so the accuracy there can be lower. Because the network never trains on your crops, every scan is a fair test:

```
cargo run --release --bin recognize -- crops/
```

The confusion matrix and the report's "Only mistakes" view show which characters are confused, for example handwriting styles that are rare in EMNIST.

## 7. Project structure

```
Cargo.toml
src/
  lib.rs              shared code used by both programs
  data_emnist.rs      EMNIST loader and batcher
  model.rs            the neural network
  training.rs         training loop and settings (TrainingConfig)
  recognize.rs        image preparation, recognition, terminal summary, HTML report
  main.rs             program 1: training
  bin/recognize.rs    program 2: recognition
emnist/               EMNIST files (you add these)
crops/                your crops for testing (optional, you add these)
artifacts/            trained model (created by training)
```

Dependencies (`Cargo.toml`):

```toml
[dependencies]
burn = { version = "0.22", features = ["train", "vision"] }
flate2 = "1"
image = { version = "0.25", default-features = false, features = ["png", "jpeg", "bmp"] }
base64 = "0.22"
```

With two programs, `[package]` also needs `default-run = "<your package name>"` so that plain `cargo run` starts the training.

## 8. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `cannot open emnist/emnist-balanced-train-images-idx3-ubyte.gz` | The files are not directly in `emnist/` in the project root. Check with `find . -name "emnist-balanced-train-images*"`. Common causes: the zip unpacked into a sub-folder, the files were placed in `src/`, or a tool removed the `.gz` ending. |
| Build error in `burn-train` about `RefCell` | Run `cargo update -p systemstat --precise 0.2.7` (see step 3). |
| `config.json should exist in the artifact folder` | No trained model yet: run the training first. |
| `cargo run` asks which binary to run | Add `default-run = "<your package name>"` under `[package]` in `Cargo.toml`. |
| Loss is `NaN`, accuracy stays around 6 % | The model has fewer than 16 outputs. Build it with `ModelConfig::new(NUM_CLASSES, …)` and delete the old `artifacts/` folder. |
| Very low accuracy on your crops | Check that the scans were turned upright before splitting and that each has 16 rows in the order 1–9, 0, A–F. A moderate gap to the EMNIST accuracy is normal: the network has never seen these writers. |
