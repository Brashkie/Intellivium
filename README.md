<div align="center">

<img src="https://raw.githubusercontent.com/Brashkie/Intellivium/main/media/intellivium.png" alt="Intellivium" width="420" />

**A high-performance Deep Learning framework with a Rust core, native to the Node.js ecosystem.**

*Forge your own neural networks — no Python, no C/C++ toolchain, no heavyweight runtime.*

<br/>

[![npm](https://img.shields.io/npm/v/intellivium?logo=npm)](https://www.npmjs.com/package/intellivium)
[![core](https://img.shields.io/badge/core-Rust-000000?logo=rust)](https://www.rust-lang.org/)
[![runtime](https://img.shields.io/badge/runtime-Node.js%2018%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![bindings](https://img.shields.io/badge/bindings-N--API-green)](https://napi.rs/)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](#-license)

**English** · [Español](./README.es.md)

</div>

---

## Overview

**Intellivium** *(formerly NeuroForge)* is a deep learning framework whose numerical core is written entirely in **Rust** and exposed to JavaScript/TypeScript through **N-API**. The goal is the power of a native ML engine with the ergonomics of the npm ecosystem: `npm install`, import, and train — with precompiled binaries per platform and **no C/C++ source, no Python, and no embedded VM**.

It draws inspiration from PyTorch, TensorFlow and Flux.jl, but makes a deliberate engineering choice: **one native language (Rust)** for the engine, **TypeScript** for the public API, and **Zig** reserved strictly for future hot kernels.

> **Why not Julia / C++?** Julia can be embedded, but it drags its full runtime (VM + LLVM + stdlib, hundreds of MB) plus JIT warm-up — impractical to ship over npm. C++ is unnecessary: Rust delivers the same low-level control and SIMD without the toolchain pain. See [Architecture](#architecture).

---

## ✨ Why Intellivium

| | |
|---|---|
| 🦀 **Rust core** | Memory-safe, fast, with a tape-based reverse-mode autograd engine built from scratch. |
| 📦 **Node-native** | Ships as prebuilt N-API binaries: `npm install` and go — no compiler required by users. |
| 🧩 **Modular** | Clean separation: engine (`neuroforge-core`) ↔ bindings (`neuroforge-napi`) ↔ API (`ts/`). |
| 🪶 **Zero heavyweight deps** | No Python interpreter, no Julia runtime, no libtorch. The whole engine is one native addon. |
| 🔓 **TypeScript-first API** | Fully typed, ergonomic surface that reads like modern JS. |
| ⚙️ **Zig-ready** | Architecture leaves a clean hook for Zig SIMD kernels when profiling demands it. |

---

## 🚦 Project Status

> **v0.16.0 · on npm.** The engine is tested and trains real models. It's still pre-1.0, so the API may evolve — and the grand vision further down is a roadmap, not a current claim.

**Available today** ✅
- Reverse-mode automatic differentiation (Wengert tape, no `Rc<RefCell>`).
- Ops: `matmul`, broadcasted bias `add`, `relu`, `sigmoid`, `tanh`, `MSE`.
- `Dense` layers with He init, sequential `Model`, **SGD & Adam** optimizers, **MSE / BCE / categorical cross-entropy** losses, **softmax** for **multi-class** output, extra activations (**LeakyReLU / ELU / GELU**) and **MAE / Huber** losses, **tensor ops & views** (add/sub/mul, matmul, reductions, one-hot, reshape/transpose/slice), plus **Dropout**, **LayerNorm**, **BatchNorm** and **Embedding** layers, **mini-batch** training with `Dataset`/`DataLoader`, **validation + early stopping + checkpoints**, custom `Dataset`, weight export/import, **gradient clipping**, **LR decay**, and model **`save`/`load`**. Losses use compensated summation and gradient norms accumulate in f64.
- **CPU-optimized, no GPU required**: vectorized kernels (AVX2 when the CPU has it, detected at runtime) and threads for large matrices.
- N-API bindings + typed TypeScript API.
- Validated end-to-end on the XOR problem (non-linear): **loss 0.247 → 0.0002**.

### CPU performance

| One epoch (256 samples, batch 64, Adam) | 0.15.0 | 0.16.0 | Speedup |
|---|---:|---:|---:|
| MLP ReLU 64→128→128→10 | 1.05 ms | 0.63 ms | 1.7× |
| MLP ReLU 64→512→512→10 | 12.9 ms | 7.3 ms | 1.8× |
| MLP Tanh 64→128→128→10 | 2.43 ms | 0.76 ms | 3.2× |
| MLP GELU 64→128→128→10 | 1.43 ms | 0.78 ms | 1.8× |
| Dense 256 + LayerNorm | 2.00 ms | 0.56 ms | 3.6× |
| Dense 256 + BatchNorm | 2.04 ms | 0.57 ms | 3.6× |

Medians on a 2-core container (Xeon 2.1 GHz). Measure on your machine with `cargo run --release -p neuroforge-core --example bench`.

Threads only kick in for large matrices. `INTELLIVIUM_THREADS` sets how many to use (`1` disables them; the default is the available cores, up to 8).

---

## 🚀 Quickstart

```bash
npm install intellivium
```

```ts
import { tensor, dense, Model } from "intellivium";

// XOR — the classic non-linear sanity check
const X = tensor([[0, 0], [0, 1], [1, 0], [1, 1]]);
const y = tensor([[0],    [1],    [1],    [0]]);

const model = new Model([
  dense(2, 8, "tanh"),
  dense(8, 1, "sigmoid"),
]);

const history = await model.train(X, y, {
  epochs: 1500,
  lr: 0.05,
  optimizer: "adam",
  loss: "bce",
});
console.log("final loss:", history.at(-1));

const pred = model.predict(X);
console.log(pred.toArray()); // ≈ [[0], [1], [1], [0]]
```

---

## Architecture

The autograd graph lives **entirely in Rust**. Only flat tensors (`Float64Array` + shape) and high-level operations cross the FFI boundary — the graph is never marshalled per-op.

```mermaid
flowchart TD
    subgraph JS["TypeScript / JavaScript"]
        A["Public API<br/>tensor · dense · Model"]
    end
    subgraph NAPI["neuroforge-napi (cdylib)"]
        B["N-API bridge<br/>flat tensors in / out"]
    end
    subgraph CORE["neuroforge-core (pure Rust)"]
        C["Autograd tape<br/>matmul · add · relu · sigmoid · tanh · mse"]
        D["nn: Dense · Model · SGD/Adam"]
        E["(future) Zig SIMD kernels"]
    end
    A -->|Float64Array + shape| B
    B --> C
    D --> C
    C -.->|hot path| E
```

**Layout**

```
Intellivium/
├── crates/
│   ├── neuroforge-core/    # pure-Rust engine: autograd + nn  ← works today
│   │   ├── src/tape.rs     #   reverse-mode AD (the heart)
│   │   ├── src/nn.rs       #   Dense, Model, train/predict
│   │   └── examples/xor.rs #   `cargo run` proof
│   └── neuroforge-napi/    # N-API bindings → .node
├── src/                    # public TypeScript API
└── examples/               # xor.mjs (Node)
```

---

## 🔧 Build from source

**Requirements:** [Rust](https://rustup.rs/) (rustup), Node.js 18+, and `@napi-rs/cli` (already a dev dependency).

```bash
# 1. test the Rust engine alone (no Node needed)
cargo run --release -p neuroforge-core --example xor

# 2. build everything (native .node + TypeScript)
npm install
npm run build

# 3. run the Node example
npm test
```

---

## 🗺️ Roadmap & Vision

The engine is the foundation. Everything below is the long-term plan, phase by phase — honest about what already ships versus what's still ahead.

**Legend:** ✅ Complete · 🟡 Partial · 🔴 Planned

### Phase 1 — Deep Learning Core · 🟡 (only multi-dtype pending)
*A stable, reliable engine.*

**Tensors**
- [ ] Data types (dtype system — currently f32 only)
- [x] Broadcasting
- [x] Basic operations
- [x] MatMul
- [x] Shape checking
- [x] Tensor views

**Autograd**
- [x] Reverse mode
- [x] Wengert tape
- [x] Gradients
- [x] Computation graph
- [x] Automatic graph release

**Neural networks**
- [x] Dense
- [x] Sequential
- [x] He initialization
- [x] ReLU
- [x] Sigmoid
- [x] Tanh
- [x] Softmax
- [x] LeakyReLU
- [x] ELU
- [x] GELU

**Loss functions**
- [x] MSE
- [x] BCE
- [x] Cross-Entropy (categorical)
- [x] MAE (L1)
- [x] Huber

**Optimizers**
- [x] SGD
- [x] Adam

**API**
- [x] TypeScript
- [x] N-API
- [x] npm

### Phase 2 — Training · ✅
*Make training a model comfortable.*

**Dataset**
- [x] Dataset
- [x] TensorDataset
- [x] Custom Dataset

**DataLoader**
- [x] Mini-batch
- [x] Shuffle
- [x] Batch iterator

**Training loop**
- [x] Validation
- [x] Early stopping
- [x] Checkpoints
- [x] Gradient clipping
- [x] Learning-rate scheduler

**Serialization**
- [x] save()
- [x] load()
- [x] exportWeights()
- [x] importWeights()

### Phase 3 — Neural Library · 🟡
*More building blocks.*

**Layers**
- [x] Dropout
- [x] BatchNorm
- [x] LayerNorm
- [x] Embedding
- [ ] Flatten
- [ ] Reshape

**CNN**
- [ ] Conv1D
- [ ] Conv2D
- [ ] Conv3D

**Pooling**
- [ ] MaxPool
- [ ] AvgPool
- [ ] Global pool

**Recurrent**
- [ ] RNN
- [ ] LSTM
- [ ] GRU

### Phase 3.5 — Advanced Optimization · ✅
*Near-term, fits the current 2D engine. Turns "compose your own algorithm" from slogan into reality.*

**Extensible optimizers**
- [x] Refactor optimizer `enum` → open `trait` (add an optimizer without editing the core)

**New-generation optimizers**
- [x] AdamW (decoupled weight decay)
- [x] Lion (sign-momentum; ~33–50% less optimizer state than Adam)
- [x] Yogi (controlled effective learning rate on noisy gradients)

**Sharpness-aware training**
- [x] SAM (Sharpness-Aware Minimization — flatter minima, better generalization)

### Phase 4 — Engine Optimization · 🟡 (current priority)
*Maximum CPU performance, before adding modern AI.*

**SIMD**
- [x] Vectorized kernels with CPU detection (AVX2)
- [x] Vectorized exp / sigmoid / tanh / softmax
- [ ] Zig, C or ASM kernels wherever they measure faster than the current ones
- [ ] Own MatMul that beats single-threaded `matrixmultiply`
- [ ] Optimized Conv

**Memory**
- [ ] Arena allocator
- [ ] Buffer pool
- [x] Copy-free parameters in the forward pass
- [x] In-place optimizers, no temporaries
- [ ] Zero copy between JS and Rust
- [ ] Tensor pool

**Parallelism**
- [x] Multi-threaded MatMul
- [ ] Persistent thread pool

**Benchmark**
- [x] Benchmarks
- [ ] Profiler

### Phase 5 — Modern Architectures · 🔴
*Where Transformers finally appear.*

**Attention**
- [ ] Self-attention
- [ ] Multi-head attention
- [ ] Positional encoding
- [ ] Rotary embeddings

**Transformers**
- [ ] Encoder
- [ ] Decoder
- [ ] GPT
- [ ] BERT

**Vision**
- [ ] Vision Transformer
- [ ] ConvNeXt

### Phase 6 — Generative Models · 🔴
- [ ] Autoencoder
- [ ] VAE
- [ ] GAN
- [ ] Diffusion

### Phase 7 — Reinforcement Learning · 🔴
- [ ] Replay buffer
- [ ] DQN
- [ ] PPO
- [ ] SAC
- [ ] Actor-Critic

### Phase 8 — ForgeLab · 🔴
*Scientific computing.*

**Linear algebra**
- [ ] LU
- [ ] QR
- [ ] SVD
- [ ] Eigen

**Numerical**
- [ ] Optimization
- [ ] ODE
- [ ] Root finding

**Statistics**
- [ ] Monte Carlo
- [ ] Distributions

### Phase 9 — Hyper-Data Engine (HDE) · 🔴

**Data**
- [ ] Lazy loading
- [ ] Streaming
- [ ] Hot cache
- [ ] Dataset cache

**Formats**
- [ ] Parquet
- [ ] Arrow
- [ ] CSV
- [ ] JSON

**Engine**
- [ ] Memory mapping
- [ ] Prefetch
- [ ] Columnar storage

### Phase 10 — Modest Hardware · 🔴
*Bigger models that fit and run on an ordinary PC, no GPU.*

**Mixed precision**
- [ ] FP16
- [ ] BF16

**Quantization**
- [ ] INT8
- [ ] INT4

### Phase 11 — Production · 🔴
- [ ] Inference engine
- [ ] Batch inference
- [ ] ONNX
- [ ] Serving
- [ ] HTTP
- [ ] gRPC

### Phase 12 — Ecosystem · 🔴
*Tooling, not AI.*

**Visualization**
- [ ] Dashboard
- [ ] Tensor inspector
- [ ] Training graphs

**Extensions**
- [ ] Plugins
- [ ] Custom layers
- [ ] Custom optimizers

**Model Hub**
- [ ] Models
- [ ] Datasets

### Phase 13 — Research · 🔴
*The most ambitious vision.*

**Distributed**
- [ ] Multi-node

**Compiler**
- [ ] Graph optimizer
- [ ] Kernel fusion

**AutoML**
- [ ] NAS
- [ ] Hyperparameter search

---

## 🔬 Exploration — under consideration

Ideas discussed for the long term. **Not committed** — listed here so they aren't lost, not as promises. Most are research-grade or depend on the N-D tensor engine.

**Primary-user strategy.** Intellivium serves three profiles; the intended order is **3 → 2 → 1**: first the *algorithm composer* (extend the engine in Rust — its real edge today), then the *theory inspector* (visualize/diagnose training), then the *edge engineer* (quantization, modest hardware, serving — the heaviest, latest work). Advanced Optimization (Phase 3.5) is the first concrete rung of this.

**Optimization & convergence theory**
- [ ] SPS — Stochastic Polyak Stepsizes (auto LR; strongest under interpolation)
- [ ] Proximal SGD / soft-thresholding (exact L1 → real sparsity, non-differentiable regularizers)
- [ ] K-FAC — Kronecker-factored second-order curvature (research-grade)
- [ ] PŁ / interpolation diagnostics (gradient norm, loss residual, convergence checks)

**Autograd evolution**
- [ ] Forward-mode & mixed AD (JVP, Hessian-vector products)
- [ ] Gradient checkpointing (recompute activations → deeper nets in fixed RAM)
- [ ] JIT kernel fusion (graph capture; fuse `ReLU(MatMul+B)`) — engine rewrite, far term

**Hardware & generalization**
- [ ] wgpu backend (WebGPU/WGSL → Vulkan/Metal/DX12, and GPU in the browser via WASM)
- [ ] VC-dimension / margin tooling (capacity & generalization diagnostics)

**Geometry & spectral**
- [ ] Cyclic feature encoding (`sin`/`cos` for periodic variables) — cheap, 2D, near-term
- [ ] Fourier Neural Operators (needs N-D + complex numbers + FFT — far term)

## 🤝 Contributing

Issues, ideas and pull requests are welcome. For substantial changes, open an issue first to discuss direction. Please keep the engine (`neuroforge-core`) free of binding/runtime concerns — that separation is intentional.

---

## ⚠️ License

**[Apache License 2.0](./LICENSE).** You may use, modify, and distribute this software under the terms of the Apache 2.0 license, including a patent grant. Copyright © 2026 Brashkie.

---

<div align="center">

⭐ **If Intellivium is useful to you, consider starring the repo.**

Built by [Brashkie](https://github.com/Brashkie)

</div>
