//! Motor de autograd (reverse-mode AD) sobre una "tape" (Wengert list).
//!
//! Sin Rc<RefCell>: cada operación registra un nodo en la cinta y `backward`
//! recorre la cinta al revés acumulando gradientes. Todo en f32 / Array2.

use ndarray::{Array2, ArrayView2, Axis, CowArray, Ix2, Zip};

use crate::kernels;
use crate::rng::Rng;

#[derive(Clone)]
enum Op {
    Leaf,
    Const,             // entrada sin gradiente (datos): el backward la salta
    Add(usize, usize), // soporta broadcast de bias (1, n) sobre (batch, n)
    MatMul(usize, usize),
    Relu(usize),
    Sigmoid(usize),
    Tanh(usize),
    Softmax(usize),                      // softmax por filas (row-wise)
    LeakyRelu(usize),                    // x>0 ? x : 0.01x
    Elu(usize),                          // x>0 ? x : e^x - 1
    Gelu(usize),                         // x * sigmoid(1.702x) (aprox.)
    Mse(usize, usize),                   // pred, target -> escalar (1,1)
    Bce(usize, usize),                   // binary cross-entropy (pred en [0,1]) -> escalar (1,1)
    Cce(usize, usize),                   // categorical cross-entropy (pred=softmax, target=one-hot)
    Mae(usize, usize),                   // mean absolute error (L1)
    Huber(usize, usize),                 // Huber loss (delta=1.0)
    Dropout(usize),                      // input (la máscara se guarda en Tape.masks)
    LayerNorm(usize, usize, usize, f32), // input, gamma, beta, eps
    BatchNorm(usize, usize, usize, f32), // input, gamma, beta, eps (stats por columna)
    Embedding(usize, usize, usize),      // indices_node, table_node, dim
}

const EPS: f32 = 1e-7;
const LEAKY_ALPHA: f32 = 0.01;
const HUBER_DELTA: f32 = 1.0;

/// Suma compensada de Neumaier (mejora de Kahan): acumula el error de redondeo
/// perdido en cada suma y lo reincorpora al final. Reduce drásticamente el error
/// en sumas largas de f32. Es serial: solo se usa en las losses, que suman pocos
/// elementos; las normas de gradientes usan `kernels::sum_sq`.
fn neumaier_sum<I: IntoIterator<Item = f32>>(iter: I) -> f32 {
    let mut sum = 0.0f32;
    let mut c = 0.0f32; // compensación acumulada
    for x in iter {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            c += (sum - t) + x;
        } else {
            c += (x - t) + sum;
        }
        sum = t;
    }
    sum + c
}

/// Suma `d` al gradiente acumulado; el primer aporte se mueve sin copiar.
fn accumulate(slot: &mut Array2<f32>, d: Array2<f32>) {
    if slot.is_empty() {
        *slot = d;
    } else {
        *slot += &d;
    }
}

/// Aplica un kernel in-place sobre una copia contigua de `x`.
fn map_with(x: ArrayView2<f32>, f: fn(&mut [f32])) -> Array2<f32> {
    let mut v = x.as_standard_layout().into_owned();
    f(v.as_slice_mut().expect("layout contiguo"));
    v
}

/// Una cinta de cómputo. Cada `Var` es un índice (usize) hacia esta cinta.
/// Los parámetros se toman prestados (`'a`): no se copian en cada paso.
pub struct Tape<'a> {
    values: Vec<CowArray<'a, f32, Ix2>>,
    ops: Vec<Op>,
    masks: std::collections::HashMap<usize, Array2<f32>>,
}

impl Default for Tape<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Tape<'a> {
    pub fn new() -> Self {
        Tape {
            values: Vec::new(),
            ops: Vec::new(),
            masks: std::collections::HashMap::new(),
        }
    }

    /// Crea una cinta reservando espacio para ~`n` nodos (evita realocaciones).
    pub fn with_capacity(n: usize) -> Self {
        Tape {
            values: Vec::with_capacity(n),
            ops: Vec::with_capacity(n),
            masks: std::collections::HashMap::new(),
        }
    }

    fn push(&mut self, value: Array2<f32>, op: Op) -> usize {
        let id = self.values.len();
        self.values.push(value.into());
        self.ops.push(op);
        id
    }

    /// Registra un tensor "hoja" (entrada o parámetro).
    pub fn leaf(&mut self, value: Array2<f32>) -> usize {
        self.push(value, Op::Leaf)
    }

    /// Registra un parámetro prestado, sin copiarlo.
    pub fn param(&mut self, value: &'a Array2<f32>) -> usize {
        self.values.push(value.view().into());
        self.ops.push(Op::Leaf);
        self.values.len() - 1
    }

    /// Registra datos prestados que no necesitan gradiente (entradas, targets).
    pub fn constant(&mut self, value: &'a Array2<f32>) -> usize {
        self.values.push(value.view().into());
        self.ops.push(Op::Const);
        self.values.len() - 1
    }

    pub fn value(&self, id: usize) -> ArrayView2<'_, f32> {
        self.values[id].view()
    }

    fn needs_grad(&self, id: usize) -> bool {
        !matches!(self.ops[id], Op::Const)
    }

    pub fn matmul(&mut self, a: usize, b: usize) -> usize {
        let v = kernels::matmul(self.value(a), self.value(b));
        self.push(v, Op::MatMul(a, b))
    }

    /// Suma con broadcast: si `b` es (1, n) y `a` es (batch, n), se expande.
    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let va = &self.values[a];
        let vb = &self.values[b];
        let v = if vb.shape()[0] == 1 && va.shape()[0] != 1 {
            va + &vb.broadcast(va.raw_dim()).expect("broadcast bias")
        } else {
            va + vb
        };
        self.push(v, Op::Add(a, b))
    }

    pub fn relu(&mut self, a: usize) -> usize {
        let v = self.values[a].mapv(|x| if x > 0.0 { x } else { 0.0 });
        self.push(v, Op::Relu(a))
    }

    pub fn sigmoid(&mut self, a: usize) -> usize {
        let v = map_with(self.value(a), kernels::sigmoid_inplace);
        self.push(v, Op::Sigmoid(a))
    }

    pub fn tanh(&mut self, a: usize) -> usize {
        let v = map_with(self.value(a), kernels::tanh_inplace);
        self.push(v, Op::Tanh(a))
    }

    /// Softmax por filas (numéricamente estable: resta el máximo de cada fila).
    pub fn softmax(&mut self, a: usize) -> usize {
        let mut out = self.value(a).as_standard_layout().into_owned();
        for mut row in out.rows_mut() {
            kernels::softmax_inplace(row.as_slice_mut().expect("fila contigua"));
        }
        self.push(out, Op::Softmax(a))
    }

    pub fn leaky_relu(&mut self, a: usize) -> usize {
        let v = self.values[a].mapv(|x| if x > 0.0 { x } else { LEAKY_ALPHA * x });
        self.push(v, Op::LeakyRelu(a))
    }

    pub fn elu(&mut self, a: usize) -> usize {
        let v = map_with(self.value(a), kernels::elu_inplace);
        self.push(v, Op::Elu(a))
    }

    pub fn gelu(&mut self, a: usize) -> usize {
        let v = map_with(self.value(a), kernels::gelu_inplace);
        self.push(v, Op::Gelu(a))
    }

    /// Mean Squared Error -> nodo escalar (1,1).
    pub fn mse(&mut self, pred: usize, target: usize) -> usize {
        let diff = &self.values[pred] - &self.values[target];
        let n = diff.len() as f32;
        let loss = neumaier_sum(diff.iter().map(|&d| d * d)) / n;
        let v = Array2::from_elem((1, 1), loss);
        self.push(v, Op::Mse(pred, target))
    }

    /// Binary Cross-Entropy -> nodo escalar (1,1). `pred` debe estar en [0,1]
    /// (típicamente salida de sigmoid). Se hace clamp por estabilidad numérica.
    pub fn bce(&mut self, pred: usize, target: usize) -> usize {
        let p = &self.values[pred];
        let t = &self.values[target];
        let n = p.len() as f32;
        let acc = neumaier_sum(p.iter().zip(t.iter()).map(|(&pi, &ti)| {
            let pc = pi.clamp(EPS, 1.0 - EPS);
            -(ti * pc.ln() + (1.0 - ti) * (1.0 - pc).ln())
        }));
        let v = Array2::from_elem((1, 1), acc / n);
        self.push(v, Op::Bce(pred, target))
    }

    /// Categorical Cross-Entropy -> nodo escalar (1,1). `pred` = salida de softmax,
    /// `target` = one-hot. Promedia por filas (muestras). Clamp por estabilidad.
    pub fn cce(&mut self, pred: usize, target: usize) -> usize {
        let p = &self.values[pred];
        let t = &self.values[target];
        let n = p.nrows() as f32;
        let acc = neumaier_sum(p.iter().zip(t.iter()).map(|(&pi, &ti)| {
            let pc = pi.clamp(EPS, 1.0);
            -(ti * pc.ln())
        }));
        let v = Array2::from_elem((1, 1), acc / n);
        self.push(v, Op::Cce(pred, target))
    }

    /// Mean Absolute Error (L1) -> escalar (1,1).
    pub fn mae(&mut self, pred: usize, target: usize) -> usize {
        let diff = &self.values[pred] - &self.values[target];
        let n = diff.len() as f32;
        let loss = neumaier_sum(diff.iter().map(|&d| d.abs())) / n;
        self.push(Array2::from_elem((1, 1), loss), Op::Mae(pred, target))
    }

    /// Huber loss (delta=1.0) -> escalar (1,1). Cuadrática cerca de 0, lineal lejos.
    pub fn huber(&mut self, pred: usize, target: usize) -> usize {
        let diff = &self.values[pred] - &self.values[target];
        let n = diff.len() as f32;
        let loss = neumaier_sum(diff.iter().map(|&e| {
            let a = e.abs();
            if a <= HUBER_DELTA {
                0.5 * e * e
            } else {
                HUBER_DELTA * (a - 0.5 * HUBER_DELTA)
            }
        })) / n;
        self.push(Array2::from_elem((1, 1), loss), Op::Huber(pred, target))
    }

    /// Inverted dropout: escala por 1/(1-p) las unidades que sobreviven.
    /// La máscara se guarda para el backward. Solo debe usarse en training.
    pub fn dropout(&mut self, a: usize, p: f32, rng: &mut Rng) -> usize {
        let keep = 1.0 - p;
        let scale = if keep > 0.0 { 1.0 / keep } else { 0.0 };
        let mask = self.values[a].mapv(|_| if rng.uniform() < keep { scale } else { 0.0 });
        let y = &self.values[a] * &mask;
        let id = self.push(y, Op::Dropout(a));
        self.masks.insert(id, mask);
        id
    }

    /// Layer Normalization por filas: y = gamma * (x-mean)/sqrt(var+eps) + beta.
    pub fn layer_norm(&mut self, a: usize, gamma: usize, beta: usize, eps: f32) -> usize {
        let mut out = self.value(a).as_standard_layout().into_owned();
        for mut row in out.rows_mut() {
            let (mean, var) = kernels::mean_var(row.as_slice().expect("fila contigua"));
            let inv = 1.0 / (var + eps).sqrt();
            Zip::from(&mut row)
                .and(self.value(gamma).row(0))
                .and(self.value(beta).row(0))
                .for_each(|x, &g, &b| *x = g * ((*x - mean) * inv) + b);
        }
        self.push(out, Op::LayerNorm(a, gamma, beta, eps))
    }

    /// Batch Normalization por columnas. Normaliza con `mean`/`var` dados
    /// (stats del batch en training, o running en eval), ambos shape (1, features).
    /// El backward recomputa las stats del batch desde la entrada (solo válido
    /// en training, que es cuando se llama a backward).
    pub fn batch_norm(
        &mut self,
        a: usize,
        gamma: usize,
        beta: usize,
        mean: &Array2<f32>,
        var: &Array2<f32>,
        eps: f32,
    ) -> usize {
        let inv = var.mapv(|v| 1.0 / (v + eps).sqrt());
        let mut out = self.value(a).as_standard_layout().into_owned();
        for mut row in out.rows_mut() {
            Zip::from(&mut row)
                .and(mean.row(0))
                .and(inv.row(0))
                .and(self.value(gamma).row(0))
                .and(self.value(beta).row(0))
                .for_each(|x, &m, &i, &g, &b| *x = g * ((*x - m) * i) + b);
        }
        self.push(out, Op::BatchNorm(a, gamma, beta, eps))
    }

    /// Embedding lookup. `idx` es un nodo con índices (batch, L) —valores f32 que
    /// se truncan a usize—, `table` es (vocab, dim). Salida: (batch, L*dim).
    pub fn embedding(&mut self, idx: usize, table: usize, dim: usize) -> usize {
        let (rows, l) = (self.values[idx].nrows(), self.values[idx].ncols());
        let vocab = self.values[table].nrows();
        let mut out = Array2::<f32>::zeros((rows, l * dim));
        for r in 0..rows {
            for li in 0..l {
                let e = (self.values[idx][[r, li]] as usize).min(vocab.saturating_sub(1));
                for d in 0..dim {
                    out[[r, li * dim + d]] = self.values[table][[e, d]];
                }
            }
        }
        self.push(out, Op::Embedding(idx, table, dim))
    }

    /// Backprop desde `out` (típicamente la loss escalar). Devuelve un gradiente
    /// por nodo, indexado por su id. Solo los `leaf`/`param` lo conservan; el de
    /// los nodos intermedios se consume y los `constant` quedan vacíos.
    pub fn backward(&self, out: usize) -> Vec<Array2<f32>> {
        let mut grads: Vec<Array2<f32>> = vec![Array2::default((0, 0)); self.ops.len()];
        grads[out] = Array2::ones(self.values[out].raw_dim());

        for i in (0..self.ops.len()).rev() {
            match self.ops[i] {
                Op::Const => {
                    grads[i] = Array2::default((0, 0));
                    continue;
                }
                Op::Leaf => {
                    if grads[i].is_empty() {
                        grads[i] = Array2::zeros(self.values[i].raw_dim());
                    }
                    continue;
                }
                _ => {}
            }
            // `take` evita clonar: este nodo ya no se vuelve a leer.
            let mut g = std::mem::take(&mut grads[i]);
            if g.is_empty() {
                continue; // no influye en `out`
            }
            match self.ops[i] {
                Op::Leaf | Op::Const => {}
                Op::Add(a, b) => {
                    if self.values[b].nrows() == 1 && g.nrows() != 1 {
                        let summed = g.sum_axis(Axis(0)).insert_axis(Axis(0));
                        accumulate(&mut grads[b], summed);
                    } else {
                        accumulate(&mut grads[b], g.clone());
                    }
                    accumulate(&mut grads[a], g);
                }
                Op::MatMul(a, b) => {
                    if self.needs_grad(b) {
                        let db = kernels::matmul(self.value(a).reversed_axes(), g.view());
                        accumulate(&mut grads[b], db);
                    }
                    if self.needs_grad(a) {
                        let da = kernels::matmul(g.view(), self.value(b).reversed_axes());
                        accumulate(&mut grads[a], da);
                    }
                }
                Op::Relu(a) => {
                    g.zip_mut_with(&self.values[a], |g, &x| *g = if x > 0.0 { *g } else { 0.0 });
                    accumulate(&mut grads[a], g);
                }
                Op::Sigmoid(a) => {
                    g.zip_mut_with(&self.values[i], |g, &y| *g *= y * (1.0 - y));
                    accumulate(&mut grads[a], g);
                }
                Op::Tanh(a) => {
                    g.zip_mut_with(&self.values[i], |g, &y| *g *= 1.0 - y * y);
                    accumulate(&mut grads[a], g);
                }
                Op::Softmax(a) => {
                    // dz = s ⊙ (g - rowsum(g ⊙ s))
                    for (mut gr, sr) in g.rows_mut().into_iter().zip(self.values[i].rows()) {
                        let dot = gr.dot(&sr);
                        gr.zip_mut_with(&sr, |g, &s| *g = s * (*g - dot));
                    }
                    accumulate(&mut grads[a], g);
                }
                Op::LeakyRelu(a) => {
                    g.zip_mut_with(&self.values[a], |g, &x| {
                        *g *= if x > 0.0 { 1.0 } else { LEAKY_ALPHA }
                    });
                    accumulate(&mut grads[a], g);
                }
                Op::Elu(a) => {
                    // x>0 -> 1 ; x<=0 -> e^x = y + 1
                    g.zip_mut_with(&self.values[i], |g, &y| {
                        *g *= if y > 0.0 { 1.0 } else { y + 1.0 }
                    });
                    accumulate(&mut grads[a], g);
                }
                Op::Gelu(a) => {
                    let mut g = g.as_standard_layout().into_owned();
                    let x = self.values[a].as_standard_layout();
                    kernels::gelu_grad(
                        g.as_slice_mut().expect("layout contiguo"),
                        x.as_slice().expect("layout contiguo"),
                    );
                    accumulate(&mut grads[a], g);
                }
                Op::Mse(p, t) => {
                    let gv = g[[0, 0]];
                    let diff = &self.values[p] - &self.values[t];
                    let n = diff.len() as f32;
                    let dp = diff.mapv(|d| d * 2.0 / n * gv);
                    accumulate(&mut grads[p], dp);
                }
                Op::Bce(p, t) => {
                    let gv = g[[0, 0]];
                    let pv = &self.values[p];
                    let tv = &self.values[t];
                    let n = pv.len() as f32;
                    let dp = ndarray::Zip::from(pv).and(tv).map_collect(|&pi, &ti| {
                        let pc = pi.clamp(EPS, 1.0 - EPS);
                        (pc - ti) / (pc * (1.0 - pc)) / n * gv
                    });
                    accumulate(&mut grads[p], dp);
                }
                Op::Cce(p, t) => {
                    let gv = g[[0, 0]];
                    let pv = &self.values[p];
                    let tv = &self.values[t];
                    let n = pv.nrows() as f32;
                    let dp = ndarray::Zip::from(pv).and(tv).map_collect(|&pi, &ti| {
                        let pc = pi.clamp(EPS, 1.0);
                        -(ti / pc) / n * gv
                    });
                    accumulate(&mut grads[p], dp);
                }
                Op::Mae(p, t) => {
                    let gv = g[[0, 0]];
                    let diff = &self.values[p] - &self.values[t];
                    let n = diff.len() as f32;
                    let dp = diff.mapv(|e| {
                        let s = if e > 0.0 {
                            1.0
                        } else if e < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                        s / n * gv
                    });
                    accumulate(&mut grads[p], dp);
                }
                Op::Huber(p, t) => {
                    let gv = g[[0, 0]];
                    let diff = &self.values[p] - &self.values[t];
                    let n = diff.len() as f32;
                    let dp = diff.mapv(|e| {
                        let g = if e.abs() <= HUBER_DELTA {
                            e
                        } else {
                            HUBER_DELTA * e.signum()
                        };
                        g / n * gv
                    });
                    accumulate(&mut grads[p], dp);
                }
                Op::Dropout(a) => {
                    g *= self.masks.get(&i).expect("dropout mask");
                    accumulate(&mut grads[a], g);
                }
                Op::LayerNorm(a, gamma, beta, eps) => {
                    let x = self.values[a].as_standard_layout();
                    let cols = x.ncols();
                    let cf = cols as f32;
                    let mut dgamma = Array2::<f32>::zeros((1, cols));
                    let mut xhat = ndarray::Array1::<f32>::zeros(cols);
                    accumulate(&mut grads[beta], g.sum_axis(Axis(0)).insert_axis(Axis(0)));
                    for (xr, mut gr) in x.rows().into_iter().zip(g.rows_mut()) {
                        let (mean, var) = kernels::mean_var(xr.as_slice().expect("fila contigua"));
                        let inv = 1.0 / (var + eps).sqrt();
                        Zip::from(&mut xhat)
                            .and(&xr)
                            .for_each(|h, &x| *h = (x - mean) * inv);
                        Zip::from(dgamma.row_mut(0))
                            .and(&gr)
                            .and(&xhat)
                            .for_each(|d, &g, &h| *d += g * h);
                        gr *= &self.value(gamma).row(0); // ahora es dL/dxhat
                        let m1 = gr.sum() / cf;
                        let m2 = gr.dot(&xhat) / cf;
                        gr.zip_mut_with(&xhat, |g, &h| *g = (*g - m1 - h * m2) * inv);
                    }
                    accumulate(&mut grads[a], g);
                    accumulate(&mut grads[gamma], dgamma);
                }
                Op::BatchNorm(a, gamma, beta, eps) => {
                    // Reduce sobre el batch. Todo se recorre por filas, en orden
                    // de memoria, con las columnas como vector.
                    let nf = g.nrows() as f32;
                    let (mean, var) = kernels::column_stats(self.value(a));
                    let inv = var.mapv(|v| 1.0 / (v + eps).sqrt());
                    let xhat = (&self.values[a] - &mean) * &inv;
                    let sum_g = g.sum_axis(Axis(0)).insert_axis(Axis(0));
                    let mut dgamma = Array2::<f32>::zeros(sum_g.raw_dim());
                    for (gr, hr) in g.rows().into_iter().zip(xhat.rows()) {
                        Zip::from(dgamma.row_mut(0))
                            .and(gr)
                            .and(hr)
                            .for_each(|d, &g, &h| *d += g * h);
                    }
                    // dx = γ/σ · (g - media(g) - xhat · media(g·xhat))
                    let k = &self.values[gamma] * &inv;
                    for (mut gr, hr) in g.rows_mut().into_iter().zip(xhat.rows()) {
                        Zip::from(&mut gr)
                            .and(hr)
                            .and(sum_g.row(0))
                            .and(dgamma.row(0))
                            .and(k.row(0))
                            .for_each(|g, &h, &sg, &sgh, &k| {
                                *g = k * (*g - sg / nf - h * (sgh / nf));
                            });
                    }
                    accumulate(&mut grads[a], g);
                    accumulate(&mut grads[gamma], dgamma);
                    accumulate(&mut grads[beta], sum_g);
                }
                Op::Embedding(idx, table, dim) => {
                    // Scatter-add del gradiente hacia las filas de la tabla usadas.
                    let (rows, l) = (self.values[idx].nrows(), self.values[idx].ncols());
                    let vocab = self.values[table].nrows();
                    let mut dtable = Array2::<f32>::zeros((vocab, dim));
                    for r in 0..rows {
                        for li in 0..l {
                            let e =
                                (self.values[idx][[r, li]] as usize).min(vocab.saturating_sub(1));
                            for d in 0..dim {
                                dtable[[e, d]] += g[[r, li * dim + d]];
                            }
                        }
                    }
                    accumulate(&mut grads[table], dtable);
                    // idx no es diferenciable: su gradiente queda en cero.
                }
            }
        }
        grads
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// La suma compensada de Neumaier conserva términos que la suma naïve de f32
    /// pierde por redondeo (caso adverso: valor grande, muchos pequeños, resta).
    #[test]
    fn neumaier_mejora_la_suma_naive() {
        let mut v = vec![1.0e8f32];
        v.resize(100_001, 1.0);
        v.push(-1.0e8);
        // exacto = 100_000
        let compensada = neumaier_sum(v.iter().copied());
        let naive: f32 = v.iter().sum();
        assert!(
            (compensada - 100_000.0).abs() < 1.0,
            "Neumaier debería dar ~100000, dio {compensada}"
        );
        // la naïve pierde precisión de forma notable
        assert!(
            (naive - 100_000.0).abs() > (compensada - 100_000.0).abs(),
            "la compensada debe ser más precisa que la naïve"
        );
    }

    /// Gradient check numérico de matmul + suma + mse contra diferencias finitas.
    #[test]
    fn matmul_gradient_matches_numeric() {
        let a = array![[1.0_f32, 2.0], [3.0, 4.0]];
        let b = array![[0.5_f32], [-1.0]];
        let target = array![[0.0_f32], [1.0]];

        let analytic = {
            let mut t = Tape::new();
            let ai = t.leaf(a.clone());
            let bi = t.leaf(b.clone());
            let z = t.matmul(ai, bi);
            let ti = t.leaf(target.clone());
            let l = t.mse(z, ti);
            let g = t.backward(l);
            g[bi].clone()
        };

        let eps = 1e-3_f32;
        for i in 0..b.len() {
            let mut bp = b.clone();
            let mut bm = b.clone();
            bp[[i, 0]] += eps;
            bm[[i, 0]] -= eps;
            let loss = |bv: &ndarray::Array2<f32>| {
                let mut t = Tape::new();
                let ai = t.leaf(a.clone());
                let bi = t.leaf(bv.clone());
                let z = t.matmul(ai, bi);
                let ti = t.leaf(target.clone());
                let l = t.mse(z, ti);
                t.value(l)[[0, 0]]
            };
            let numeric = (loss(&bp) - loss(&bm)) / (2.0 * eps);
            assert!(
                (analytic[[i, 0]] - numeric).abs() < 1e-2,
                "grad[{i}]: analytic={} numeric={}",
                analytic[[i, 0]],
                numeric
            );
        }
    }

    /// Gradient check de todas las operaciones no lineales y de normalización,
    /// respecto a la entrada y a los parámetros (gamma, beta).
    #[test]
    fn gradientes_coinciden_con_diferencias_finitas() {
        type Build = fn(&mut Tape, usize, usize, usize) -> usize;
        let ops: [(&str, Build); 9] = [
            ("relu", |t, x, _, _| t.relu(x)),
            ("sigmoid", |t, x, _, _| t.sigmoid(x)),
            ("tanh", |t, x, _, _| t.tanh(x)),
            ("softmax", |t, x, _, _| t.softmax(x)),
            ("leaky_relu", |t, x, _, _| t.leaky_relu(x)),
            ("elu", |t, x, _, _| t.elu(x)),
            ("gelu", |t, x, _, _| t.gelu(x)),
            ("layer_norm", |t, x, g, b| t.layer_norm(x, g, b, 1e-5)),
            ("batch_norm", |t, x, g, b| {
                let (m, v) = kernels::column_stats(t.value(x));
                t.batch_norm(x, g, b, &m, &v, 1e-5)
            }),
        ];
        let mut rng = Rng::new(9);
        let mut rand = |r, c| Array2::from_shape_fn((r, c), |_| rng.normal());
        let base = [rand(5, 11), rand(1, 11), rand(1, 11)];
        let target = rand(5, 11);
        for (name, op) in ops {
            let run = |p: &[Array2<f32>; 3]| {
                let mut t = Tape::new();
                let ids = [t.param(&p[0]), t.param(&p[1]), t.param(&p[2])];
                let y = op(&mut t, ids[0], ids[1], ids[2]);
                let ti = t.constant(&target);
                let l = t.mse(y, ti);
                let grads = t.backward(l);
                assert!(grads[ti].is_empty(), "un constant no lleva gradiente");
                (t.value(l)[[0, 0]], ids.map(|i| grads[i].clone()))
            };
            let (_, analytic) = run(&base);
            for k in 0..3 {
                assert_eq!(analytic[k].dim(), base[k].dim());
                for (at, &want) in analytic[k].indexed_iter() {
                    let eps = 5e-3;
                    let (mut hi, mut lo) = (base.clone(), base.clone());
                    hi[k][at] += eps;
                    lo[k][at] -= eps;
                    let num = (run(&hi).0 - run(&lo).0) / (2.0 * eps);
                    assert!(
                        (num - want).abs() < 2e-3,
                        "{name} param {k} {at:?}: analítico {want}, numérico {num}"
                    );
                }
            }
        }
    }
}
