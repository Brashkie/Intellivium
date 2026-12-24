//! Benchmarks con Criterion del bucle de entrenamiento y las capas de
//! normalización. Ejecutar: `cargo bench -p neuroforge-core`.
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use neuroforge_core::{Activation, Adam, Layer, Loss, Model, Optimizer, Rng, TrainConfig};

fn cfg(epochs: usize, batch: usize, loss: Loss, opt: Box<dyn Optimizer>) -> TrainConfig {
    TrainConfig {
        epochs,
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

/// MLP 64->128->128->10, batch 64, un paso de entrenamiento (fwd+bwd+update).
fn bench_mlp_step(c: &mut Criterion) {
    let mut rng = Rng::new(42);
    let x = Array2::from_shape_fn((256, 64), |_| rng.normal());
    let y = Array2::from_shape_fn((256, 10), |(i, j)| if j == i % 10 { 1.0 } else { 0.0 });

    c.bench_function("mlp_64-128-128-10_epoch_b64", |b| {
        b.iter_batched(
            || {
                let mut r = Rng::new(42);
                Model::new(vec![
                    Layer::dense(64, 128, Activation::Relu, &mut r),
                    Layer::dense(128, 128, Activation::Relu, &mut r),
                    Layer::dense(128, 10, Activation::Softmax, &mut r),
                ])
            },
            |mut model| {
                model.train(&x, &y, &cfg(1, 64, Loss::Cce, Box::<Adam>::default()));
            },
            criterion::BatchSize::SmallInput,
        );
    });
}

/// LayerNorm en modelos de distintos anchos (mide el efecto de Welford 1-pasada).
fn bench_layernorm(c: &mut Criterion) {
    let mut group = c.benchmark_group("layernorm_epoch");
    for &feat in &[64usize, 256, 512] {
        let mut rng = Rng::new(7);
        let x = Array2::from_shape_fn((128, feat), |_| rng.normal());
        let y = Array2::from_shape_fn((128, 1), |_| rng.uniform());
        group.bench_with_input(BenchmarkId::from_parameter(feat), &feat, |b, &feat| {
            b.iter_batched(
                || {
                    let mut r = Rng::new(7);
                    Model::new(vec![
                        Layer::dense(feat, feat, Activation::Relu, &mut r),
                        Layer::layer_norm(feat),
                        Layer::dense(feat, 1, Activation::Sigmoid, &mut r),
                    ])
                },
                |mut model| {
                    model.train(&x, &y, &cfg(1, 32, Loss::Mse, Box::<Adam>::default()));
                },
                criterion::BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3))
        .sample_size(20);
    targets = bench_mlp_step, bench_layernorm
}
criterion_main!(benches);
