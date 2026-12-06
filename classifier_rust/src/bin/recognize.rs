//! Program 2: recognise characters with the trained network.
//!
//!     cargo run --release --bin recognize -- <image or folder> [report.html]
//!
//! - one image:  prints the character and the top-3 guesses
//! - a folder:   prints accuracy + confusion matrix and writes an HTML report

use std::path::Path;

use burn::prelude::*;
use classifier_rust::recognize;

const ARTIFACT_DIR: &str = "target/guide";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: cargo run --release --bin recognize -- <image or folder> [report.html]");
        std::process::exit(1);
    }
    let input = Path::new(&args[1]);
    let report = args.get(2).map(String::as_str).unwrap_or("report.html");

    let device = Device::default();
    let predictions = recognize::recognize(ARTIFACT_DIR, input, &device);
    recognize::print_summary(&predictions);

    if input.is_dir() {
        recognize::write_report(&predictions, Path::new(report));
        println!("\nReport written to {report} (open it in a browser)");
    }
}