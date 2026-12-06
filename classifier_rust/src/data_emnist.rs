use std::{fs::File, io::Read, path::Path};

use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{Dataset, DatasetError, InMemDataset},
    },
    prelude::*,
};
use flate2::read::GzDecoder;

/// The 16 classes kept from EMNIST: label i -> CLASSES[i].
pub const CLASSES: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F',
];
pub const NUM_CLASSES: usize = CLASSES.len();

#[derive(Clone, Debug)]
pub struct EmnistItem {
    /// Pixel values 0-255, white ink on black, upright.
    pub image: [[f32; 28]; 28],
    /// 0-15, see CLASSES.
    pub label: u8,
}

/// EMNIST "balanced", restricted to the digits 0-9 and the letters A-F.
///
/// Reads the files from NIST's `gzip.zip` (unzip it into `dir`):
/// `emnist-balanced-{train,test}-{images-idx3,labels-idx1}-ubyte.gz`
pub struct EmnistDataset {
    dataset: InMemDataset<EmnistItem>,
}

impl EmnistDataset {
    pub fn train(dir: impl AsRef<Path>) -> Self {
        Self::new(dir.as_ref(), "train")
    }

    pub fn test(dir: impl AsRef<Path>) -> Self {
        Self::new(dir.as_ref(), "test")
    }

    fn new(dir: &Path, split: &str) -> Self {
        let images = read_idx(&dir.join(format!("emnist-balanced-{split}-images-idx3-ubyte.gz")), 2051);
        let labels = read_idx(&dir.join(format!("emnist-balanced-{split}-labels-idx1-ubyte.gz")), 2049);

        let items = labels
            .iter()
            .enumerate()
            // In "balanced", 0-9 are the digits and 10-35 are A-Z: keep 0-15.
            .filter(|&(_, &label)| (label as usize) < NUM_CLASSES)
            .map(|(i, &label)| {
                let pixels = &images[i * 784..(i + 1) * 784];
                let mut image = [[0f32; 28]; 28];
                for row in 0..28 {
                    for col in 0..28 {
                        // EMNIST images are stored transposed.
                        image[row][col] = pixels[col * 28 + row] as f32;
                    }
                }
                EmnistItem { image, label }
            })
            .collect();

        Self { dataset: InMemDataset::new(items) }
    }
}

impl Dataset<EmnistItem> for EmnistDataset {
    fn get(&self, index: usize) -> Result<EmnistItem, DatasetError> {
        self.dataset.get(index)
    }

    fn len(&self) -> usize {
        self.dataset.len()
    }
}

/// Read a gzipped idx file (the MNIST file format) and return its data
/// bytes, without the header.
fn read_idx(path: &Path, expected_magic: u32) -> Vec<u8> {
    let file = File::open(path).unwrap_or_else(|e| panic!("cannot open {}: {e}", path.display()));
    let mut bytes = Vec::new();
    GzDecoder::new(file)
        .read_to_end(&mut bytes)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));

    let magic = u32::from_be_bytes(bytes[0..4].try_into().unwrap());
    assert_eq!(magic, expected_magic, "{} is not the expected idx file", path.display());
    // Header: magic number + one 4-byte size per dimension (images: 3, labels: 1).
    let dims = (magic & 0xff) as usize;
    bytes.split_off(4 + 4 * dims)
}

#[derive(Clone, Default)]
pub struct EmnistBatcher {}

#[derive(Clone, Debug)]
pub struct EmnistBatch {
    pub images: Tensor<3>,
    pub targets: Tensor<1, Int>,
}

impl Batcher<EmnistItem, EmnistBatch> for EmnistBatcher {
    fn batch(&self, items: Vec<EmnistItem>, device: &Device) -> EmnistBatch {
        let images = items
            .iter()
            .map(|item| TensorData::from(item.image))
            .map(|data| Tensor::<2>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, 28, 28]))
            // Scale to [0, 1], then normalise. Approximate EMNIST values;
            // exact numbers matter little, as long as training and
            // recognition use the same ones.
            .map(|tensor| ((tensor / 255) - 0.17) / 0.33)
            .collect();

        let targets = items
            .iter()
            .map(|item| Tensor::<1, Int>::from_data([item.label as i64], device))
            .collect();

        let images = Tensor::cat(images, 0);
        let targets = Tensor::cat(targets, 0);

        EmnistBatch { images, targets }
    }
}