//! NeuroForge core — motor de deep learning en Rust puro (sin C/C++).
//!
//! Tres piezas:
//! - `tape`: autograd reverse-mode sobre una cinta.
//! - `nn`:   capas densas + modelo secuencial + train/predict.
//! - `rng`:  RNG mínimo para inicialización.

mod kernels;
pub mod nn;
pub mod rng;
pub mod tape;

pub use nn::{
    optimizer_from_name, Activation, Adam, AdamW, BatchNorm, Dense, Embedding, Layer, LayerNorm,
    Lion, Loss, Model, Optimizer, Sgd, TrainConfig, TrainResult, Yogi,
};
pub use rng::Rng;
pub use tape::Tape;
