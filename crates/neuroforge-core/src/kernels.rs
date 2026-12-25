//! Kernels numéricos de CPU: producto matricial con hilos, estadísticas y
//! funciones elementales vectorizables.
//!
//! Los bucles están escritos para que el compilador los vectorice (carriles
//! independientes, sin saltos). En x86_64 cada kernel se compila dos veces,
//! base y AVX2, y se elige en ejecución: el mismo binario sirve en CPUs antiguas
//! y ambas variantes dan el mismo resultado (no se usa FMA).

use std::sync::OnceLock;

use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, ArrayViewMut2, Axis};

const LANES: usize = 8;

/// Multiplicaciones mínimas por hilo: por debajo, lanzar el hilo cuesta más.
const MIN_MACS_PER_THREAD: usize = 8_000_000;

/// Compila `$body` en versión base y AVX2, y despacha según la CPU.
macro_rules! simd {
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block) => {
        $(#[$doc])*
        pub(crate) fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn base($($arg: $ty),*) $(-> $ret)? $body

            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                unsafe fn avx2($($arg: $ty),*) $(-> $ret)? {
                    base($($arg),*)
                }
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: se acaba de comprobar que la CPU soporta AVX2.
                    return unsafe { avx2($($arg),*) };
                }
            }
            base($($arg),*)
        }
    };
}

/// Hilos para matrices grandes: `INTELLIVIUM_THREADS` (1 = sin hilos) o, por
/// defecto, los núcleos disponibles con un máximo de 8.
fn num_threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("INTELLIVIUM_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(8)))
    })
}

/// C = A·B. Matrices grandes se reparten entre hilos; el resto va directo.
pub(crate) fn matmul(a: ArrayView2<f32>, b: ArrayView2<f32>) -> Array2<f32> {
    let macs = a.nrows() * a.ncols() * b.ncols();
    if macs < 2 * MIN_MACS_PER_THREAD {
        return a.dot(&b);
    }
    matmul_threads(a, b, num_threads().min(macs / MIN_MACS_PER_THREAD))
}

fn matmul_threads(a: ArrayView2<f32>, b: ArrayView2<f32>, threads: usize) -> Array2<f32> {
    let (m, n) = (a.nrows(), b.ncols());
    // Se parte la dimensión más larga de C; cada hilo escribe un trozo disjunto.
    let axis = if m >= n { Axis(0) } else { Axis(1) };
    let len = m.max(n);
    let threads = threads.min(len);
    if threads <= 1 {
        return a.dot(&b);
    }
    // Trozos múltiplos de 16 para no partir los bloques del micro-kernel.
    let size = len.div_ceil(threads).next_multiple_of(16);
    let mut c = Array2::zeros((m, n));
    let run = |i: usize, mut part: ArrayViewMut2<f32>| {
        let from = i * size;
        let to = from + part.len_of(axis);
        let slice = ndarray::Slice::from(from..to);
        if axis == Axis(0) {
            general_mat_mul(1.0, &a.slice_axis(axis, slice), &b, 0.0, &mut part);
        } else {
            general_mat_mul(1.0, &a, &b.slice_axis(axis, slice), 0.0, &mut part);
        }
    };
    std::thread::scope(|s| {
        let mut parts = c.axis_chunks_iter_mut(axis, size).enumerate();
        let first = parts.next();
        for (i, part) in parts {
            let run = &run;
            s.spawn(move || run(i, part));
        }
        if let Some((i, part)) = first {
            run(i, part);
        }
    });
    c
}

simd! {
    /// Media y varianza (sesgada) en dos pasadas con 8 acumuladores.
    fn mean_var(x: &[f32]) -> (f32, f32) {
        let n = x.len() as f32;
        let chunks = x.chunks_exact(LANES);
        let rest = chunks.remainder();
        let mut acc = [0.0f32; LANES];
        for k in chunks.clone() {
            for i in 0..LANES {
                acc[i] += k[i];
            }
        }
        let mean = (acc.iter().sum::<f32>() + rest.iter().sum::<f32>()) / n;
        let mut acc = [0.0f32; LANES];
        for k in chunks {
            for i in 0..LANES {
                let d = k[i] - mean;
                acc[i] += d * d;
            }
        }
        let tail: f32 = rest.iter().map(|v| (v - mean) * (v - mean)).sum();
        (mean, (acc.iter().sum::<f32>() + tail) / n)
    }
}

/// Media y varianza (sesgada) por columna. Recorre la matriz por filas, en el
/// orden de memoria, acumulando todas las columnas a la vez.
pub(crate) fn column_stats(x: ArrayView2<f32>) -> (Array2<f32>, Array2<f32>) {
    let nf = x.nrows() as f32;
    let mut mean = Array2::<f32>::zeros((1, x.ncols()));
    let mut var = Array2::<f32>::zeros((1, x.ncols()));
    for row in x.rows() {
        mean.row_mut(0).zip_mut_with(&row, |m, &v| *m += v);
    }
    mean.mapv_inplace(|m| m / nf);
    for row in x.rows() {
        ndarray::Zip::from(var.row_mut(0))
            .and(row)
            .and(mean.row(0))
            .for_each(|s, &v, &m| *s += (v - m) * (v - m));
    }
    var.mapv_inplace(|s| s / nf);
    (mean, var)
}

simd! {
    /// Suma de cuadrados acumulada en f64: sin pérdida apreciable de precisión.
    fn sum_sq(x: &[f32]) -> f64 {
        let chunks = x.chunks_exact(LANES);
        let tail: f64 = chunks.remainder().iter().map(|&v| v as f64 * v as f64).sum();
        let mut acc = [0.0f64; LANES];
        for k in chunks {
            for i in 0..LANES {
                let v = k[i] as f64;
                acc[i] += v * v;
            }
        }
        acc.iter().sum::<f64>() + tail
    }
}

/// e^x sin saltos: x = n·ln2 + r, con e^r por polinomio (coeficientes de Cephes)
/// y 2^n construido directamente en los bits del exponente. Error relativo < 3e-7
/// en [-87, 88]; fuera de ese rango satura.
#[inline(always)]
fn exp(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0; // 1.5·2^23: al sumarlo, redondea a entero
    let x = x.clamp(-87.0, 88.0);
    let z = x * std::f32::consts::LOG2_E + ROUND;
    let n = z - ROUND;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let mut p = 1.987_569_1e-4f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 0.5;
    let er = p * r * r + r + 1.0;
    let pow2 = f32::from_bits(z.to_bits().wrapping_add(127) << 23);
    er * pow2
}

/// Logística: 1 / (1 + e^-x).
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// tanh: polinomio impar cerca de 0 (evita cancelación) y exponencial lejos.
#[inline(always)]
fn tanh(x: f32) -> f32 {
    let a = x.abs();
    let s = x * x;
    let mut p = -5.704_988_7e-3f32;
    p = p * s + 2.063_909e-2;
    p = p * s - 5.373_971_6e-2;
    p = p * s + 1.333_144_2e-1;
    p = p * s - 3.333_328e-1;
    let near = p * s * x + x;
    let far = (1.0 - 2.0 / (exp(2.0 * a) + 1.0)).copysign(x);
    if a < 0.625 {
        near
    } else {
        far
    }
}

pub(crate) const GELU_C: f32 = 1.702;

simd! {
    fn sigmoid_inplace(x: &mut [f32]) {
        x.iter_mut().for_each(|v| *v = sigmoid(*v));
    }
}
simd! {
    fn tanh_inplace(x: &mut [f32]) {
        x.iter_mut().for_each(|v| *v = tanh(*v));
    }
}
simd! {
    fn elu_inplace(x: &mut [f32]) {
        x.iter_mut().for_each(|v| *v = if *v > 0.0 { *v } else { exp(*v) - 1.0 });
    }
}
simd! {
    /// GELU aproximada: x · sigmoid(1.702·x).
    fn gelu_inplace(x: &mut [f32]) {
        x.iter_mut().for_each(|v| *v *= sigmoid(GELU_C * *v));
    }
}
simd! {
    /// g ⊙ gelu'(x), con gelu' = s + c·x·s·(1-s).
    fn gelu_grad(g: &mut [f32], x: &[f32]) {
        g.iter_mut().zip(x).for_each(|(g, &x)| {
            let s = sigmoid(GELU_C * x);
            *g *= s + x * GELU_C * s * (1.0 - s);
        });
    }
}
simd! {
    /// Softmax de una fila (resta el máximo por estabilidad).
    fn softmax_inplace(row: &mut [f32]) {
        let m = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        row.iter_mut().for_each(|v| *v = exp(*v - m));
        let sum: f32 = row.iter().sum();
        row.iter_mut().for_each(|v| *v /= sum);
    }
}

/// Constantes de un paso de Adam/AdamW (`c1`, `c2`: correcciones de sesgo).
#[derive(Clone, Copy)]
pub(crate) struct AdamStep {
    pub lr: f32,
    pub b1: f32,
    pub b2: f32,
    pub c1: f32,
    pub c2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl AdamStep {
    /// Actualiza un escalar. El weight decay va desacoplado (AdamW).
    #[inline(always)]
    pub(crate) fn apply(&self, p: &mut f32, g: f32, m: &mut f32, v: &mut f32) {
        *m = self.b1 * *m + (1.0 - self.b1) * g;
        *v = self.b2 * *v + (1.0 - self.b2) * g * g;
        let update = *m * self.c1 / ((*v * self.c2).sqrt() + self.eps);
        *p -= self.lr * (update + self.weight_decay * *p);
    }
}

simd! {
    fn adam(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], k: AdamStep) {
        for (((p, &g), m), v) in p.iter_mut().zip(g).zip(m).zip(v) {
            k.apply(p, g, m, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Contra un triple bucle en f64, con varios repartos y con transpuestas.
    #[test]
    fn matmul_con_hilos_coincide_con_referencia() {
        let mut rng = Rng::new(3);
        for &(m, k, n) in &[
            (1, 5, 1),
            (3, 4, 50),
            (50, 4, 3),
            (33, 70, 90),
            (130, 60, 40),
        ] {
            let a = Array2::from_shape_fn((m, k), |_| rng.normal());
            let b = Array2::from_shape_fn((k, n), |_| rng.normal());
            let bt = b.t().as_standard_layout().to_owned();
            for threads in [1, 2, 3, 8] {
                for c in [
                    matmul_threads(a.view(), b.view(), threads),
                    matmul_threads(a.view(), bt.t(), threads),
                ] {
                    for ((i, j), &got) in c.indexed_iter() {
                        let want: f64 = (0..k).map(|p| a[[i, p]] as f64 * b[[p, j]] as f64).sum();
                        assert!((got as f64 - want).abs() < 1e-3, "({m},{k},{n}) x{threads}");
                    }
                }
            }
        }
    }

    /// Por encima del umbral, `matmul` reparte entre hilos y da lo mismo que `dot`.
    #[test]
    fn matmul_grande_coincide_con_dot() {
        let mut rng = Rng::new(4);
        let a = Array2::from_shape_fn((260, 260), |_| rng.normal());
        let b = Array2::from_shape_fn((260, 260), |_| rng.normal());
        for (x, y) in matmul(a.view(), b.view()).iter().zip(a.dot(&b).iter()) {
            assert!((x - y).abs() < 1e-3);
        }
    }

    #[test]
    fn estadisticas_coinciden_con_f64() {
        let mut rng = Rng::new(5);
        for n in [1usize, 7, 8, 9, 64, 257] {
            let x = Array2::from_shape_fn((1, n), |_| 100.0 + rng.normal());
            let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            let (m, v) = mean_var(x.as_slice().unwrap());
            let (cm, cv) = column_stats(x.t());
            for (m, v) in [(m, v), (cm[[0, 0]], cv[[0, 0]])] {
                assert!((m as f64 - mean).abs() < 1e-4, "media n={n}");
                assert!((v as f64 - var).abs() < 1e-3, "varianza n={n}");
            }
        }
    }

    #[test]
    fn sum_sq_no_pierde_terminos_pequenos() {
        let mut x = vec![1.0f32; 100_003];
        x[0] = 1.0e4;
        assert_eq!(sum_sq(&x), 1.0e8 + 100_002.0);
    }

    /// Error frente a f64 en una malla densa, y comportamiento en los extremos.
    #[test]
    fn funciones_elementales_precisas() {
        for i in -86_000..=87_000 {
            let x = i as f32 * 1e-3;
            let e = (x as f64).exp();
            assert!(((exp(x) as f64 - e) / e).abs() < 3e-7, "exp({x})");
            let t = (x as f64).tanh();
            assert!((tanh(x) as f64 - t).abs() <= 3e-7 * t.abs(), "tanh({x})");
            let s = 1.0 / (1.0 + (-x as f64).exp());
            assert!((sigmoid(x) as f64 - s).abs() < 3e-7, "sigmoid({x})");
        }
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(tanh(0.0), 0.0);
        assert_eq!(tanh(f32::INFINITY), 1.0);
        assert_eq!(tanh(f32::NEG_INFINITY), -1.0);
        assert_eq!(sigmoid(f32::INFINITY), 1.0);
        assert!(sigmoid(f32::NEG_INFINITY) < 1e-37);
        assert!(exp(f32::NAN).is_nan() && tanh(f32::NAN).is_nan());
    }
}
