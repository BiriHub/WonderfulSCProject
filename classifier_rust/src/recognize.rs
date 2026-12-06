//! Recognise characters with the trained model.
//!
//! - A single image: prints the character and the top-3 guesses.
//! - A folder (searched recursively, e.g. the splitter's `crops/` folder):
//!   classifies every image, prints accuracy and a confusion matrix when
//!   the true labels are known, and writes an HTML report with every crop.
//!
//! True labels are taken from the splitter's file names `rRR_cCC.png`:
//! the row gives the character (r00 = '1' ... r08 = '9', r09 = '0',
//! r10 = 'A' ... r15 = 'F').

use std::{
    fmt::Write as _,
    fs,
    io::Cursor,
    path::{Path, PathBuf},
};

use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use burn::{
    data::dataloader::batcher::Batcher, prelude::*, store::ModuleRecord,
    tensor::activation::softmax,
};
use image::{GrayImage, Luma, imageops::FilterType};

use crate::{
    data_emnist::{CLASSES, EmnistBatcher, EmnistItem, NUM_CLASSES},
    model::Model,
    training::TrainingConfig,
};

/// Character written in each row of the sheets.
const ROW_ORDER: [char; 16] = [
    '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', 'A', 'B', 'C', 'D', 'E', 'F',
];

pub struct Prediction {
    pub path: PathBuf,
    /// Sub-folder the image came from (one per scan), "" for a single file.
    pub group: String,
    /// True label (index into CLASSES), if known from the file name.
    pub expected: Option<usize>,
    /// Best guesses: (class index, probability), best first.
    pub top: Vec<(usize, f32)>,
    /// The 28x28 image the network saw (0-255, white on black).
    pub input: [[f32; 28]; 28],
}

impl Prediction {
    pub fn predicted(&self) -> usize {
        self.top[0].0
    }
    pub fn confidence(&self) -> f32 {
        self.top[0].1
    }
    pub fn correct(&self) -> Option<bool> {
        self.expected.map(|e| e == self.predicted())
    }
}

// --------------------------------------------------------------------------
// Preprocessing: a crop (dark ink on white) -> an EMNIST-like 28x28 image
// --------------------------------------------------------------------------

/// Turn a crop into what the network was trained on: white ink on black,
/// contrast normalised, character centred in a square with EMNIST's border
/// (the character fills 24 of the 28 pixels), 28x28.
pub fn prepare_image(img: &GrayImage) -> [[f32; 28]; 28] {
    let (w, h) = img.dimensions();
    let ink = |x: u32, y: u32| 255.0 - img.get_pixel(x, y)[0] as f32;

    // Tight box around the ink.
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    let mut values = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let v = ink(x, y);
            if v > 20.0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                values.push(v);
            }
        }
    }
    if values.is_empty() {
        return [[0.0; 28]; 28];
    }

    // Contrast: the 95th-percentile ink level becomes full white
    // (a percentile, so a single noisy pixel can't decide it).
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let level = values[(values.len() - 1) * 95 / 100].max(1.0);

    // Centre the character in a square canvas with a border.
    let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
    let side = bw.max(bh);
    let border = (side as f32 * 2.0 / 24.0).round() as u32;
    let size = side + 2 * border;
    let mut canvas = GrayImage::new(size, size); // black
    let (ox, oy) = (border + (side - bw) / 2, border + (side - bh) / 2);
    for y in 0..bh {
        for x in 0..bw {
            let v = (ink(x0 + x, y0 + y) * 255.0 / level).clamp(0.0, 255.0);
            canvas.put_pixel(ox + x, oy + y, Luma([v as u8]));
        }
    }

    let small = image::imageops::resize(&canvas, 28, 28, FilterType::Triangle);
    let mut out = [[0f32; 28]; 28];
    for (y, row) in out.iter_mut().enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            *v = small.get_pixel(x as u32, y as u32)[0] as f32;
        }
    }
    out
}

/// True label from a splitter file name like `r10_c03.png` (row 10 = 'A').
pub fn label_from_filename(path: &Path) -> Option<usize> {
    let stem = path.file_stem()?.to_str()?;
    let row: usize = stem.strip_prefix('r')?.split('_').next()?.parse().ok()?;
    let ch = *ROW_ORDER.get(row)?;
    CLASSES.iter().position(|&c| c == ch)
}

// --------------------------------------------------------------------------
// Model
// --------------------------------------------------------------------------

/// Load the model saved by training (`config.json` + `model.bpk`).
pub fn load_model(artifact_dir: &str, device: &Device) -> Model {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("config.json should exist in the artifact folder; run training first");
    let record = ModuleRecord::load(format!("{artifact_dir}/model.bpk"))
        .expect("model.bpk should exist in the artifact folder; run training first");
    config.model.init(device).load_record(record)
}

/// Classify prepared images in batches; returns the top-3 per image.
fn classify(model: &Model, images: &[[[f32; 28]; 28]], device: &Device) -> Vec<Vec<(usize, f32)>> {
    let batcher = EmnistBatcher::default(); // same normalisation as in training
    let mut out = Vec::with_capacity(images.len());
    for chunk in images.chunks(256) {
        let items = chunk
            .iter()
            .map(|&image| EmnistItem { image, label: 0 })
            .collect();
        let batch = batcher.batch(items, device);
        let probs = softmax(model.forward(batch.images), 1);
        let probs: Vec<f32> = probs.into_data().convert::<f32>().to_vec().unwrap();
        for p in probs.chunks(NUM_CLASSES) {
            let mut idx: Vec<usize> = (0..NUM_CLASSES).collect();
            idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
            out.push(idx.iter().take(3).map(|&i| (i, p[i])).collect());
        }
    }
    out
}

fn find_images(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            find_images(&p, out);
        } else if matches!(
            p.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()).as_deref(),
            Some("png" | "jpg" | "jpeg" | "bmp")
        ) {
            out.push(p);
        }
    }
}

/// Classify one image file or every image in a folder.
pub fn recognize(artifact_dir: &str, input: &Path, device: &Device) -> Vec<Prediction> {
    let mut paths = Vec::new();
    if input.is_dir() {
        find_images(input, &mut paths);
    } else {
        paths.push(input.to_path_buf());
    }
    let model = load_model(artifact_dir, device);
    let images: Vec<_> = paths
        .iter()
        .map(|p| {
            let img = image::open(p)
                .unwrap_or_else(|e| panic!("cannot open {}: {e}", p.display()))
                .to_luma8();
            prepare_image(&img)
        })
        .collect();
    let tops = classify(&model, &images, device);

    paths
        .into_iter()
        .zip(images)
        .zip(tops)
        .map(|((path, input_img), top)| {
            let group = path
                .parent()
                .filter(|_| input.is_dir())
                .and_then(|p| p.strip_prefix(input).ok())
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            Prediction { expected: label_from_filename(&path), path, group, top, input: input_img }
        })
        .collect()
}

// --------------------------------------------------------------------------
// Results: terminal summary
// --------------------------------------------------------------------------

fn pct(a: usize, b: usize) -> f64 {
    if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 }
}

pub fn print_summary(preds: &[Prediction]) {
    if preds.len() == 1 {
        let p = &preds[0];
        println!("{}: '{}' ({:.1}%)", p.path.display(), CLASSES[p.predicted()], 100.0 * p.confidence());
        let top: Vec<String> =
            p.top.iter().map(|&(c, pr)| format!("{} {:.1}%", CLASSES[c], 100.0 * pr)).collect();
        println!("  top 3: {}", top.join(", "));
        return;
    }

    let labelled: Vec<&Prediction> = preds.iter().filter(|p| p.expected.is_some()).collect();
    println!("{} images, {} with a known label", preds.len(), labelled.len());
    if labelled.is_empty() {
        return;
    }

    // Per folder (scan)
    let mut groups: Vec<String> = labelled.iter().map(|p| p.group.clone()).collect();
    groups.dedup();
    println!("\nAccuracy per folder:");
    for g in &groups {
        let ps: Vec<_> = labelled.iter().filter(|p| &p.group == g).collect();
        let ok = ps.iter().filter(|p| p.correct() == Some(true)).count();
        println!("  {:<20} {:>4}/{:<4} {:6.1}%", if g.is_empty() { "." } else { g }, ok, ps.len(), pct(ok, ps.len()));
    }
    let ok = labelled.iter().filter(|p| p.correct() == Some(true)).count();
    println!("  {:<20} {:>4}/{:<4} {:6.1}%", "TOTAL", ok, labelled.len(), pct(ok, labelled.len()));

    // Confusion matrix: rows = true character, columns = predicted
    let m = confusion(&labelled);
    println!("\nConfusion matrix (rows = true, columns = predicted):");
    print!("     ");
    for c in CLASSES {
        print!("{c:>4}");
    }
    println!("   acc");
    for (t, row) in m.iter().enumerate() {
        print!("  {}  ", CLASSES[t]);
        for (p, &n) in row.iter().enumerate() {
            if n == 0 {
                print!("{:>4}", ".");
            } else if p == t {
                print!("{n:>4}");
            } else {
                print!("\x1b[31m{n:>4}\x1b[0m"); // mistakes in red
            }
        }
        let total: usize = row.iter().sum();
        println!(" {:5.1}%", pct(row[t], total));
    }

    // Most frequent mistakes
    let mut mistakes: Vec<(usize, usize, usize)> = Vec::new();
    for (t, row) in m.iter().enumerate() {
        for (p, &n) in row.iter().enumerate() {
            if p != t && n > 0 {
                mistakes.push((n, t, p));
            }
        }
    }
    mistakes.sort_by(|a, b| b.cmp(a));
    if !mistakes.is_empty() {
        println!("\nMost frequent mistakes:");
        for (n, t, p) in mistakes.iter().take(8) {
            println!("  {} read as {}: {n}x", CLASSES[*t], CLASSES[*p]);
        }
    }
}

fn confusion(labelled: &[&Prediction]) -> [[usize; NUM_CLASSES]; NUM_CLASSES] {
    let mut m = [[0usize; NUM_CLASSES]; NUM_CLASSES];
    for p in labelled {
        m[p.expected.unwrap()][p.predicted()] += 1;
    }
    m
}

// --------------------------------------------------------------------------
// Results: HTML report
// --------------------------------------------------------------------------

fn png_base64(img: &GrayImage) -> String {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
    BASE64.encode(buf.into_inner())
}

fn thumbnail(path: &Path) -> String {
    let img = image::open(path).unwrap().to_luma8();
    let (w, h) = img.dimensions();
    let s = 64.0 / w.max(h) as f32;
    let small = if s < 1.0 {
        image::imageops::resize(&img, ((w as f32 * s) as u32).max(1), ((h as f32 * s) as u32).max(1), FilterType::Triangle)
    } else {
        img
    };
    png_base64(&small)
}

fn input_base64(input: &[[f32; 28]; 28]) -> String {
    let mut img = GrayImage::new(28, 28);
    for (y, row) in input.iter().enumerate() {
        for (x, &v) in row.iter().enumerate() {
            img.put_pixel(x as u32, y as u32, Luma([v as u8]));
        }
    }
    png_base64(&img)
}

/// Write a self-contained HTML report (open it in any browser).
pub fn write_report(preds: &[Prediction], path: &Path) {
    let labelled: Vec<&Prediction> = preds.iter().filter(|p| p.expected.is_some()).collect();
    let ok = labelled.iter().filter(|p| p.correct() == Some(true)).count();
    let mut h = String::new();

    h.push_str(r#"<!DOCTYPE html><html><head><meta charset="utf-8"><title>Character recognition report</title>
<style>
body{font-family:system-ui,sans-serif;margin:24px;color:#222;background:#fafafa}
h1{margin:0 0 4px} .sub{color:#666;margin-bottom:20px}
.cards{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:10px;padding:12px 16px;min-width:120px}
.card b{display:block;font-size:26px}
table.cm{border-collapse:collapse;margin:8px 0 24px;font-size:13px}
table.cm td,table.cm th{width:30px;height:26px;text-align:center;border:1px solid #eee}
table.cm th{background:#f2f2f2}
.controls{margin:8px 0 12px} button{padding:6px 12px;border-radius:6px;border:1px solid #ccc;background:#fff;cursor:pointer}
button.on{background:#222;color:#fff}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:8px;margin-bottom:28px}
.tile{background:#fff;border:2px solid #ddd;border-radius:8px;padding:6px;text-align:center;font-size:12px}
.tile.ok{border-color:#59b36b} .tile.bad{border-color:#e0533d;background:#fff4f2}
.imgs{display:flex;justify-content:center;align-items:center;gap:6px;height:66px}
.imgs img.orig{max-height:64px;max-width:64px}
.imgs img.net{width:42px;height:42px;image-rendering:pixelated;border-radius:3px}
.pred{font-size:22px;font-weight:600;margin-top:2px}
.conf{color:#666} .exp{color:#e0533d;font-weight:600}
body.errors .tile.ok{display:none}
</style></head><body>
<h1>Character recognition report</h1>
<div class="sub">Each tile: original crop · what the network sees (28×28) · prediction and confidence. Hover a tile for the top-3 guesses and the file name.</div>
"#);

    // Summary cards
    let _ = write!(h, r#"<div class="cards"><div class="card">Images<b>{}</b></div>"#, preds.len());
    if !labelled.is_empty() {
        let _ = write!(
            h,
            r#"<div class="card">Accuracy<b>{:.1}%</b>{} / {}</div><div class="card">Mistakes<b>{}</b></div>"#,
            pct(ok, labelled.len()), ok, labelled.len(), labelled.len() - ok
        );
    }
    h.push_str("</div>");

    // Confusion matrix as a heat map
    if !labelled.is_empty() {
        let m = confusion(&labelled);
        let max_off = m.iter().enumerate()
            .flat_map(|(t, r)| r.iter().enumerate().filter(move |(p, _)| *p != t).map(|(_, &n)| n))
            .max().unwrap_or(1).max(1);
        h.push_str("<h2>Confusion matrix</h2><div class='sub'>Rows: true character · columns: predicted. Green = correct, red = mistakes (darker = more).</div><table class='cm'><tr><th></th>");
        for c in CLASSES {
            let _ = write!(h, "<th>{c}</th>");
        }
        h.push_str("<th>acc</th></tr>");
        for (t, row) in m.iter().enumerate() {
            let total: usize = row.iter().sum();
            let _ = write!(h, "<tr><th>{}</th>", CLASSES[t]);
            for (p, &n) in row.iter().enumerate() {
                let style = if n == 0 {
                    String::new()
                } else if p == t {
                    format!("background:rgba(89,179,107,{:.2})", 0.25 + 0.6 * n as f32 / total.max(1) as f32)
                } else {
                    format!("background:rgba(224,83,61,{:.2})", 0.2 + 0.7 * n as f32 / max_off as f32)
                };
                let _ = write!(h, "<td style='{style}'>{}</td>", if n == 0 { String::new() } else { n.to_string() });
            }
            let _ = write!(h, "<td><b>{:.0}%</b></td></tr>", pct(row[t], total));
        }
        h.push_str("</table>");
    }

    // Tiles, grouped by folder
    h.push_str(r#"<h2>All images</h2><div class="controls"><button id="all" class="on" onclick="document.body.classList.remove('errors');this.classList.add('on');document.getElementById('err').classList.remove('on')">Show all</button> <button id="err" onclick="document.body.classList.add('errors');this.classList.add('on');document.getElementById('all').classList.remove('on')">Only mistakes</button></div>"#);
    let mut groups: Vec<String> = preds.iter().map(|p| p.group.clone()).collect();
    groups.dedup();
    for g in &groups {
        let ps: Vec<&Prediction> = preds.iter().filter(|p| &p.group == g).collect();
        let lab: Vec<_> = ps.iter().filter(|p| p.expected.is_some()).collect();
        let okg = lab.iter().filter(|p| p.correct() == Some(true)).count();
        let title = if g.is_empty() { "images".to_string() } else { g.clone() };
        if lab.is_empty() {
            let _ = write!(h, "<h3>{title}</h3><div class='grid'>");
        } else {
            let _ = write!(h, "<h3>{title} — {:.1}% ({okg}/{})</h3><div class='grid'>", pct(okg, lab.len()), lab.len());
        }
        for p in ps {
            let class = match p.correct() {
                Some(true) => "tile ok",
                Some(false) => "tile bad",
                None => "tile",
            };
            let tip: Vec<String> = p.top.iter().map(|&(c, pr)| format!("{} {:.1}%", CLASSES[c], 100.0 * pr)).collect();
            let name = p.path.file_name().unwrap().to_string_lossy();
            let _ = write!(
                h,
                r#"<div class="{class}" title="{name} — {}"><div class="imgs"><img class="orig" src="data:image/png;base64,{}"><img class="net" src="data:image/png;base64,{}"></div><div class="pred">{}</div><div class="conf">{:.0}%</div>"#,
                tip.join(", "), thumbnail(&p.path), input_base64(&p.input), CLASSES[p.predicted()], 100.0 * p.confidence()
            );
            if p.correct() == Some(false) {
                let _ = write!(h, r#"<div class="exp">should be {}</div>"#, CLASSES[p.expected.unwrap()]);
            }
            h.push_str("</div>");
        }
        h.push_str("</div>");
    }
    h.push_str("</body></html>");
    fs::write(path, h).unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
}