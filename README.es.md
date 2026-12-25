<div align="center">

<img src="https://raw.githubusercontent.com/Brashkie/Intellivium/main/media/intellivium.png" alt="Intellivium" width="420" />

**Framework de Deep Learning de alto rendimiento con núcleo en Rust, nativo del ecosistema Node.js.**

*Forja tus propias redes neuronales — sin Python, sin toolchain de C/C++, sin runtimes pesados.*

<br/>

[![npm](https://img.shields.io/npm/v/intellivium?logo=npm)](https://www.npmjs.com/package/intellivium)
[![core](https://img.shields.io/badge/núcleo-Rust-000000?logo=rust)](https://www.rust-lang.org/)
[![runtime](https://img.shields.io/badge/runtime-Node.js%2018%2B-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![bindings](https://img.shields.io/badge/bindings-N--API-green)](https://napi.rs/)
[![license](https://img.shields.io/badge/licencia-Apache--2.0-blue)](#-licencia)

[English](./README.md) · **Español**

</div>

---

## Resumen

**Intellivium** *(antes NeuroForge)* es un framework de deep learning cuyo núcleo numérico está escrito enteramente en **Rust** y expuesto a JavaScript/TypeScript mediante **N-API**. El objetivo: la potencia de un motor ML nativo con la comodidad del ecosistema npm: `npm install`, importar y entrenar — con binarios precompilados por plataforma y **sin código C/C++, sin Python y sin VM embebida**.

Se inspira en PyTorch, TensorFlow y Flux.jl, pero toma una decisión de ingeniería deliberada: **un solo lenguaje nativo (Rust)** para el motor, **TypeScript** para el API público, y **Zig** reservado estrictamente para futuros kernels calientes.

> **¿Por qué no Julia / C++?** Julia se puede embeber, pero arrastra su runtime completo (VM + LLVM + stdlib, cientos de MB) más el calentamiento del JIT — inviable para distribuir por npm. C++ es innecesario: Rust da el mismo control de bajo nivel y SIMD sin el dolor de toolchains. Ver [Arquitectura](#arquitectura).

---

## ✨ Por qué Intellivium

| | |
|---|---|
| 🦀 **Núcleo en Rust** | Seguro en memoria, rápido, con un motor de autograd reverse-mode sobre *tape*, hecho desde cero. |
| 📦 **Nativo de Node** | Se distribuye como binarios N-API precompilados: `npm install` y listo, sin compilar nada. |
| 🧩 **Modular** | Separación limpia: motor (`neuroforge-core`) ↔ bindings (`neuroforge-napi`) ↔ API (`ts/`). |
| 🪶 **Cero deps pesadas** | Sin intérprete de Python, sin runtime de Julia, sin libtorch. Todo el motor es un solo addon nativo. |
| 🔓 **API TypeScript-first** | Superficie totalmente tipada y ergonómica, con sabor a JS moderno. |
| ⚙️ **Listo para Zig** | La arquitectura deja un hook limpio para kernels SIMD en Zig cuando el perfilado lo pida. |

---

## 🚦 Estado del proyecto

> **v0.16.0 · en npm.** El motor está probado y entrena modelos de verdad. Aún es pre-1.0, así que el API puede evolucionar — y la visión grande más abajo es un roadmap, no una afirmación actual.

**Disponible hoy** ✅
- Diferenciación automática reverse-mode (tape de Wengert, sin `Rc<RefCell>`).
- Operaciones: `matmul`, `add` con broadcast de bias, `relu`, `sigmoid`, `tanh`, `MSE`.
- Capas `Dense` (init He), `Model` secuencial, optimizadores **SGD y Adam**, losses **MSE / BCE / cross-entropy categórica**, **softmax** para salida **multiclase**, activaciones extra (**LeakyReLU / ELU / GELU**) y losses **MAE / Huber**, **ops y vistas de tensor** (add/sub/mul, matmul, reducciones, one-hot, reshape/transpose/slice), además de capas **Dropout**, **LayerNorm**, **BatchNorm** y **Embedding**, **mini-batches** con `Dataset`/`DataLoader`, **validación + early stopping + checkpoints**, `Dataset` custom, export/import de pesos, **gradient clipping**, **decaimiento de lr** y **`save`/`load`** de modelos. Losses con suma compensada y normas de gradiente acumuladas en f64.
- **Optimizado para CPU, no necesita GPU**: kernels vectorizados (AVX2 si la CPU lo tiene, detectado al ejecutar) e hilos para matrices grandes.
- Bindings N-API + API TypeScript tipado.
- Validado de punta a punta en XOR (no lineal): **loss 0.247 → 0.0002**.

### Rendimiento en CPU

| Una época (256 muestras, batch 64, Adam) | 0.15.0 | 0.16.0 | Mejora |
|---|---:|---:|---:|
| MLP ReLU 64→128→128→10 | 1.05 ms | 0.63 ms | 1.7× |
| MLP ReLU 64→512→512→10 | 12.9 ms | 7.3 ms | 1.8× |
| MLP Tanh 64→128→128→10 | 2.43 ms | 0.76 ms | 3.2× |
| MLP GELU 64→128→128→10 | 1.43 ms | 0.78 ms | 1.8× |
| Dense 256 + LayerNorm | 2.00 ms | 0.56 ms | 3.6× |
| Dense 256 + BatchNorm | 2.04 ms | 0.57 ms | 3.6× |

Medianas en un contenedor de 2 núcleos (Xeon 2.1 GHz). Mídelo en tu equipo con `cargo run --release -p neuroforge-core --example bench`.

Los hilos solo se activan en matrices grandes. `INTELLIVIUM_THREADS` fija cuántos usar (`1` los desactiva; por defecto, los núcleos disponibles hasta 8).

---

## 🚀 Inicio rápido

```bash
npm install intellivium
```

```ts
import { tensor, dense, Model } from "intellivium";

// XOR — la prueba no lineal clásica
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
console.log("loss final:", history.at(-1));

const pred = model.predict(X);
console.log(pred.toArray()); // ≈ [[0], [1], [1], [0]]
```

---

## Arquitectura

El grafo de autograd vive **enteramente en Rust**. Hacia JS solo cruzan tensores planos (`Float64Array` + shape) y operaciones de alto nivel — el grafo nunca se marshalea por operación.

```mermaid
flowchart TD
    subgraph JS["TypeScript / JavaScript"]
        A["API pública<br/>tensor · dense · Model"]
    end
    subgraph NAPI["neuroforge-napi (cdylib)"]
        B["Puente N-API<br/>tensores planos in / out"]
    end
    subgraph CORE["neuroforge-core (Rust puro)"]
        C["Tape de autograd<br/>matmul · add · relu · sigmoid · tanh · mse"]
        D["nn: Dense · Model · SGD/Adam"]
        E["(futuro) Kernels SIMD en Zig"]
    end
    A -->|Float64Array + shape| B
    B --> C
    D --> C
    C -.->|ruta caliente| E
```

**Estructura**

```
Intellivium/
├── crates/
│   ├── neuroforge-core/    # motor puro-Rust: autograd + nn  ← funciona hoy
│   │   ├── src/tape.rs     #   AD reverse-mode (el corazón)
│   │   ├── src/nn.rs       #   Dense, Model, train/predict
│   │   └── examples/xor.rs #   prueba con `cargo run`
│   └── neuroforge-napi/    # bindings N-API → .node
├── src/                     # API pública en TypeScript
└── examples/               # xor.mjs (Node)
```

---

## 🔧 Compilar desde el código

**Requisitos:** [Rust](https://rustup.rs/) (rustup), Node.js 18+, y `@napi-rs/cli` (ya está como dev dependency).

```bash
# 1. probar solo el motor Rust (sin Node)
cargo run --release -p neuroforge-core --example xor

# 2. compilar todo (.node nativo + TypeScript)
npm install
npm run build

# 3. correr el ejemplo en Node
npm test
```

---

## 🗺️ Roadmap y visión

El motor es la base. Todo lo de abajo es el plan a largo plazo, fase por fase — honesto sobre lo que **ya existe** frente a lo que falta.

**Leyenda:** ✅ Completo · 🟡 Parcial · 🔴 Planeado

### Fase 1 — Núcleo de Deep Learning · 🟡 (solo falta multi-dtype)
*Un motor estable y confiable.*

**Tensores**
- [ ] Tipos de datos (sistema de dtypes — por ahora solo f32)
- [x] Broadcasting
- [x] Operaciones básicas
- [x] MatMul
- [x] Shape checking
- [x] Tensor Views

**Autograd**
- [x] Reverse Mode
- [x] Wengert Tape
- [x] Gradientes
- [x] Grafo computacional
- [x] Liberación automática del grafo

**Redes neuronales**
- [x] Dense
- [x] Sequential
- [x] Inicialización He
- [x] ReLU
- [x] Sigmoid
- [x] Tanh
- [x] Softmax
- [x] LeakyReLU
- [x] ELU
- [x] GELU

**Funciones de pérdida**
- [x] MSE
- [x] BCE
- [x] Cross Entropy (categórica)
- [x] MAE (L1)
- [x] Huber

**Optimizadores**
- [x] SGD
- [x] Adam

**API**
- [x] TypeScript
- [x] NAPI
- [x] npm

### Fase 2 — Entrenamiento · ✅
*Que entrenar un modelo sea cómodo.*

**Dataset**
- [x] Dataset
- [x] TensorDataset
- [x] Custom Dataset

**DataLoader**
- [x] Mini Batch
- [x] Shuffle
- [x] Batch Iterator

**Entrenamiento**
- [x] Validation
- [x] Early Stopping
- [x] Checkpoints
- [x] Gradient Clipping
- [x] Learning Rate Scheduler

**Serialización**
- [x] save()
- [x] load()
- [x] exportWeights()
- [x] importWeights()

### Fase 3 — Biblioteca Neural · 🟡
*Agregar más bloques.*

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
- [ ] Global Pool

**Redes recurrentes**
- [ ] RNN
- [ ] LSTM
- [ ] GRU

### Fase 3.5 — Optimización Avanzada · ✅
*A corto plazo, encaja en el motor 2D actual. Convierte "compón tu propio algoritmo" de eslogan en realidad.*

**Optimizadores extensibles**
- [x] Refactor del optimizador `enum` → `trait` abierto (añadir un optimizador sin editar el core)

**Optimizadores de nueva generación**
- [x] AdamW (weight decay desacoplado)
- [x] Lion (momentum por signo; ~33–50% menos estado que Adam)
- [x] Yogi (tasa efectiva controlada ante gradientes ruidosos)

**Entrenamiento consciente de la nitidez**
- [x] SAM (Sharpness-Aware Minimization — mínimos más planos, mejor generalización)

### Fase 4 — Optimización del Motor · 🟡 (prioridad actual)
*Máximo rendimiento en CPU, antes de agregar IA moderna.*

**SIMD**
- [x] Kernels vectorizados con detección de CPU (AVX2)
- [x] exp / sigmoid / tanh / softmax vectorizados
- [ ] Kernels en Zig, C o ASM donde superen a los actuales al medirlos
- [ ] MatMul propio que supere a `matrixmultiply` con un hilo
- [ ] Conv optimizada

**Memoria**
- [ ] Arena Allocator
- [ ] Buffer Pool
- [x] Parámetros sin copia en el forward
- [x] Optimizadores in-place, sin temporales
- [ ] Zero Copy entre JS y Rust
- [ ] Tensor Pool

**Paralelismo**
- [x] MatMul multihilo
- [ ] Pool de hilos persistente

**Benchmark**
- [x] Benchmarks
- [ ] Profiler

### Fase 5 — Arquitecturas Modernas · 🔴
*Aquí recién aparecen los Transformers.*

**Attention**
- [ ] Self Attention
- [ ] Multi Head Attention
- [ ] Positional Encoding
- [ ] Rotary Embeddings

**Transformers**
- [ ] Encoder
- [ ] Decoder
- [ ] GPT
- [ ] BERT

**Vision**
- [ ] Vision Transformer
- [ ] ConvNeXt

### Fase 6 — Modelos Generativos · 🔴
- [ ] Autoencoder
- [ ] VAE
- [ ] GAN
- [ ] Diffusion

### Fase 7 — Reinforcement Learning · 🔴
- [ ] Replay Buffer
- [ ] DQN
- [ ] PPO
- [ ] SAC
- [ ] Actor Critic

### Fase 8 — ForgeLab · 🔴
*Computación científica.*

**Álgebra**
- [ ] LU
- [ ] QR
- [ ] SVD
- [ ] Eigen

**Numérico**
- [ ] Optimización
- [ ] ODE
- [ ] Root Finding

**Estadística**
- [ ] Monte Carlo
- [ ] Distribuciones

### Fase 9 — Hyper Data Engine (HDE) · 🔴

**Datos**
- [ ] Lazy Loading
- [ ] Streaming
- [ ] Hot Cache
- [ ] Dataset Cache

**Formatos**
- [ ] Parquet
- [ ] Arrow
- [ ] CSV
- [ ] JSON

**Engine**
- [ ] Memory Mapping
- [ ] Prefetch
- [ ] Columnar Storage

### Fase 10 — Hardware modesto · 🔴
*Que modelos más grandes quepan y corran en una PC común, sin GPU.*

**Mixed Precision**
- [ ] FP16
- [ ] BF16

**Quantization**
- [ ] INT8
- [ ] INT4

### Fase 11 — Producción · 🔴
- [ ] Inference Engine
- [ ] Batch Inference
- [ ] ONNX
- [ ] Serving
- [ ] HTTP
- [ ] gRPC

### Fase 12 — Ecosistema · 🔴
*Herramientas, no IA.*

**Visualización**
- [ ] Dashboard
- [ ] Tensor Inspector
- [ ] Training Graphs

**Extensiones**
- [ ] Plugins
- [ ] Custom Layers
- [ ] Custom Optimizers

**Model Hub**
- [ ] Modelos
- [ ] Datasets

### Fase 13 — Investigación · 🔴
*La visión más ambiciosa.*

**Distribuido**
- [ ] Multi Nodo

**Compilador**
- [ ] Graph Optimizer
- [ ] Kernel Fusion

**AutoML**
- [ ] NAS
- [ ] Hyperparameter Search

---

## 🔬 Exploración — bajo consideración

Ideas charladas para el largo plazo. **No comprometidas** — se listan para no perderlas, no como promesas. La mayoría son de nivel investigación o dependen del tensor N-D.

**Estrategia de usuario primario.** Intellivium sirve a tres perfiles; el orden previsto es **3 → 2 → 1**: primero el *compositor de algoritmos* (extender el motor en Rust — su ventaja real hoy), luego el *inspector teórico* (visualizar/diagnosticar el entrenamiento), y por último el *ingeniero de borde* (cuantización, hardware modesto, serving — el trabajo más pesado y lejano). La Optimización Avanzada (Fase 3.5) es el primer peldaño concreto de esto.

**Optimización y teoría de convergencia**
- [ ] SPS — Stochastic Polyak Stepsizes (LR automático; más fuerte bajo interpolación)
- [ ] Proximal SGD / soft-thresholding (L1 exacto → sparsity real, regularizadores no diferenciables)
- [ ] K-FAC — curvatura de segundo orden por producto de Kronecker (nivel investigación)
- [ ] Diagnóstico PŁ / interpolación (norma del gradiente, residuo de pérdida, chequeos de convergencia)

**Evolución del autograd**
- [ ] Modo directo y mixto (JVP, productos Hessiana-vector)
- [ ] Gradient checkpointing (recomputar activaciones → redes más profundas con RAM fija)
- [ ] Fusión de kernels JIT (captura de grafo; fusionar `ReLU(MatMul+B)`) — reescritura del motor, muy a futuro

**Hardware y generalización**
- [ ] Backend wgpu (WebGPU/WGSL → Vulkan/Metal/DX12, y GPU en el navegador vía WASM)
- [ ] Herramientas de dimensión VC / margen (diagnóstico de capacidad y generalización)

**Geometría y espectral**
- [ ] Codificación cíclica de features (`sin`/`cos` para variables periódicas) — barato, 2D, a corto plazo
- [ ] Fourier Neural Operators (requiere N-D + números complejos + FFT — muy a futuro)

## 🤝 Contribuciones

Se aceptan issues, ideas y pull requests. Para cambios grandes, abre primero un issue para alinear la dirección. Por favor mantén el motor (`neuroforge-core`) libre de detalles de bindings/runtime — esa separación es intencional.

---

## ⚠️ Licencia

**[Apache License 2.0](./LICENSE).** Puedes usar, modificar y distribuir este software bajo los términos de la licencia Apache 2.0, que incluye una concesión de patentes. Copyright © 2026 Brashkie.

---

<div align="center">

⭐ **Si Intellivium te resulta útil, considera darle una estrella al repo.**

Hecho por [Brashkie](https://github.com/Brashkie)

</div>
