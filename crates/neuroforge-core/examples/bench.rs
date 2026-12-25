//! Benchmark del motor con `std::time`, sin dependencias externas.
//! Mide SOLO el trabajo (la creación del modelo y los datos queda fuera).
//!   cargo run --release -p neuroforge-core --example bench
use std::hint::black_box;
use std::time::Instant;

use ndarray::Array2;
use neuroforge_core::{Activation, Adam, Layer, Loss, Model, Rng, TrainConfig};

/// Mediana y mínimo (µs) de `samples` corridas, tras 5 de calentamiento.
fn bench<F: FnMut()>(name: &str, samples: usize, mut f: F) {
    for _ in 0..5 {
        f();
    }
    let mut t: Vec<f64> = (0..samples)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    t.sort_by(|a, b| a.total_cmp(b));
    println!(
        "{name:<26} mediana {:>10.1} µs   min {:>10.1} µs",
        t[samples / 2],
        t[0]
    );
}

fn train(name: &str, inp: usize, out: usize, loss: Loss, layers: Vec<Layer>, rng: &mut Rng) {
    let x = Array2::from_shape_fn((256, inp), |_| rng.normal());
    let y = Array2::from_shape_fn((256, out), |(i, j)| if j == i % out { 1.0 } else { 0.0 });
    let mut model = Model::new(layers);
    let mut cfg = TrainConfig::adam(1, 1e-4);
    cfg.optimizer = Box::<Adam>::default();
    cfg.loss = loss;
    cfg.batch_size = 64;
    // Una época = 4 pasos (forward + backward + update) de batch 64.
    bench(name, 60, || {
        black_box(model.train(&x, &y, &cfg));
    });
}

fn main() {
    let mut r = Rng::new(42);

    for (name, h) in [("mlp_relu_128", 128usize), ("mlp_relu_512", 512)] {
        let layers = vec![
            Layer::dense(64, h, Activation::Relu, &mut r),
            Layer::dense(h, h, Activation::Relu, &mut r),
            Layer::dense(h, 10, Activation::Softmax, &mut r),
        ];
        train(name, 64, 10, Loss::Cce, layers, &mut r);
    }

    for (name, act) in [
        ("mlp_tanh_128", Activation::Tanh),
        ("mlp_gelu_128", Activation::Gelu),
    ] {
        let layers = vec![
            Layer::dense(64, 128, act, &mut r),
            Layer::dense(128, 128, act, &mut r),
            Layer::dense(128, 10, Activation::Softmax, &mut r),
        ];
        train(name, 64, 10, Loss::Cce, layers, &mut r);
    }

    let layers = vec![
        Layer::dense(64, 256, Activation::Relu, &mut r),
        Layer::layer_norm(256),
        Layer::dense(256, 10, Activation::Softmax, &mut r),
    ];
    train("layernorm_256", 64, 10, Loss::Cce, layers, &mut r);

    let layers = vec![
        Layer::dense(64, 256, Activation::Relu, &mut r),
        Layer::batch_norm(256),
        Layer::dense(256, 10, Activation::Softmax, &mut r),
    ];
    train("batchnorm_256", 64, 10, Loss::Cce, layers, &mut r);

    let model = Model::new(vec![
        Layer::dense(64, 256, Activation::Relu, &mut r),
        Layer::dense(256, 256, Activation::Relu, &mut r),
        Layer::dense(256, 10, Activation::Softmax, &mut r),
    ]);
    let x = Array2::from_shape_fn((256, 64), |_| r.normal());
    bench("predict_256x256", 200, || {
        black_box(model.predict(&x));
    });
}
