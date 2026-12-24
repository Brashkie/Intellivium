//! Micro-benchmark del bucle de entrenamiento y las capas de normalización,
//! con `std::time` y estadística simple (muestras + media/min/desv. estándar).
//! Sin dependencias externas. Ejecutar en release:
//!   cargo run --release -p neuroforge-core --example bench
use std::time::Instant;

use ndarray::Array2;
use neuroforge_core::{Activation, Adam, Layer, Loss, Model, Optimizer, Rng, TrainConfig};

/// Corre `f` `warmup` veces (descartadas) y luego `samples` veces, midiendo cada
/// repetición, e imprime media, mínimo y desviación estándar en microsegundos.
fn bench<F: FnMut()>(name: &str, warmup: usize, samples: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e6); // µs
    }
    let n = times.len() as f64;
    let mean = times.iter().sum::<f64>() / n;
    let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let var = times.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / n;
    let sd = var.sqrt();
    println!(
        "{name:<28}  media {mean:>9.2} µs   min {min:>9.2} µs   ±{sd:>7.2} µs   (n={samples})"
    );
}

fn cfg(batch: usize, loss: Loss, opt: Box<dyn Optimizer>) -> TrainConfig {
    TrainConfig {
        epochs: 1,
        lr: 0.01,
        loss,
        optimizer: opt,
        batch_size: batch,
        grad_clip: 0.0,
        lr_decay: 1.0,
        patience: 0,
        min_delta: 0.0,
        restore_best: false,
        sam_rho: 0.0,
    }
}

fn main() {
    // --- MLP 64->128->128->10, batch 64, una época ---
    {
        let mut rng = Rng::new(42);
        let x = Array2::from_shape_fn((256, 64), |_| rng.normal());
        let y = Array2::from_shape_fn((256, 10), |(i, j)| if j == i % 10 { 1.0 } else { 0.0 });
        bench("mlp_64-128-128-10_b64", 5, 50, || {
            let mut r = Rng::new(42);
            let mut model = Model::new(vec![
                Layer::dense(64, 128, Activation::Relu, &mut r),
                Layer::dense(128, 128, Activation::Relu, &mut r),
                Layer::dense(128, 10, Activation::Softmax, &mut r),
            ]);
            model.train(&x, &y, &cfg(64, Loss::Cce, Box::<Adam>::default()));
        });
    }

    // --- LayerNorm a varios anchos (mide el efecto de Welford 1-pasada) ---
    for &feat in &[64usize, 256, 512] {
        let mut rng = Rng::new(7);
        let x = Array2::from_shape_fn((128, feat), |_| rng.normal());
        let y = Array2::from_shape_fn((128, 1), |_| rng.uniform());
        bench(&format!("layernorm_{feat}feat_b32"), 5, 50, || {
            let mut r = Rng::new(7);
            let mut model = Model::new(vec![
                Layer::dense(feat, feat, Activation::Relu, &mut r),
                Layer::layer_norm(feat),
                Layer::dense(feat, 1, Activation::Sigmoid, &mut r),
            ]);
            model.train(&x, &y, &cfg(32, Loss::Mse, Box::<Adam>::default()));
        });
    }
}
