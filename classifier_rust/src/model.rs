use burn::{
    nn::{
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d,
        Relu,
        conv::{Conv2d, Conv2dConfig},
        pool::{MaxPool2d, MaxPool2dConfig},
    },
    prelude::*,
};

/// Conv -> BatchNorm -> ReLU, keeping the image size ("same" padding).
#[derive(Module, Debug)]
pub struct ConvBlock {
    conv: Conv2d,
    norm: BatchNorm,
    activation: Relu,
}

impl ConvBlock {
    fn new(channels: [usize; 2], device: &Device) -> Self {
        Self {
            conv: Conv2dConfig::new(channels, [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            norm: BatchNormConfig::new(channels[1]).init(device),
            activation: Relu::new(),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.activation.forward(self.norm.forward(self.conv.forward(x)))
    }
}

#[derive(Module, Debug)]
pub struct Model {
    block1: ConvBlock,
    block2: ConvBlock,
    block3: ConvBlock,
    block4: ConvBlock,
    pool: MaxPool2d,
    conv_dropout: Dropout,
    linear1: Linear,
    linear2: Linear,
    dropout: Dropout,
    activation: Relu,
}

#[derive(Config, Debug)]
pub struct ModelConfig {
    num_classes: usize,
    hidden_size: usize,
    #[config(default = "0.5")]
    dropout: f64,
    #[config(default = "0.25")]
    conv_dropout: f64,
}

impl ModelConfig {
    /// Returns the initialized model.
    pub fn init(&self, device: &Device) -> Model {
        Model {
            block1: ConvBlock::new([1, 32], device),
            block2: ConvBlock::new([32, 32], device),
            block3: ConvBlock::new([32, 64], device),
            block4: ConvBlock::new([64, 64], device),
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            conv_dropout: DropoutConfig::new(self.conv_dropout).init(),
            linear1: LinearConfig::new(64 * 7 * 7, self.hidden_size).init(device),
            linear2: LinearConfig::new(self.hidden_size, self.num_classes).init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            activation: Relu::new(),
        }
    }
}

impl Model {
    /// # Shapes
    ///   - Images [batch_size, 28, 28]
    ///   - Output [batch_size, num_classes]
    pub fn forward(&self, images: Tensor<3>) -> Tensor<2> {
        let [batch_size, height, width] = images.dims();
        let x = images.reshape([batch_size, 1, height, width]);

        // Stage 1: strokes and edges, 28x28 -> 14x14
        let x = self.block1.forward(x); // [batch, 32, 28, 28]
        let x = self.block2.forward(x); // [batch, 32, 28, 28]
        let x = self.conv_dropout.forward(self.pool.forward(x)); // [batch, 32, 14, 14]

        // Stage 2: curves, corners, junctions, 14x14 -> 7x7
        let x = self.block3.forward(x); // [batch, 64, 14, 14]
        let x = self.block4.forward(x); // [batch, 64, 14, 14]
        let x = self.conv_dropout.forward(self.pool.forward(x)); // [batch, 64, 7, 7]

        // Classifier
        let x = x.reshape([batch_size, 64 * 7 * 7]);
        let x = self.activation.forward(self.linear1.forward(x));
        let x = self.dropout.forward(x);
        self.linear2.forward(x) // [batch, num_classes]
    }
}