
use burn::{optim::AdamConfig, prelude::*};
use classifier_rust::{data_emnist::NUM_CLASSES, model::ModelConfig, training::{self, TrainingConfig}};

const ARTIFACT_DIR: &str = "target/guide";
const EMNIST_DIR: &str = "emnist";

fn main() {
    let device = Device::default();
    let config = TrainingConfig::new(ModelConfig::new(NUM_CLASSES, 512), AdamConfig::new());
    training::train(ARTIFACT_DIR, EMNIST_DIR, config, device);
}