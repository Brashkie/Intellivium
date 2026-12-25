# Changelog

Todos los cambios notables se documentan aquí.
Formato basado en [Keep a Changelog](https://keepachangelog.com/),
versionado [SemVer](https://semver.org/).

## [Unreleased]

## [0.16.0] - 2026-12-24
### Performance
Entrenamiento entre 1.7× y 3.6× más rápido que la 0.15.0 según la red. Medianas,
contenedor de 2 núcleos (Xeon 2.1 GHz):

| Una época (256 muestras, batch 64, Adam) | 0.15.0 | 0.16.0 | Mejora |
|---|---:|---:|---:|
| MLP ReLU 64→128→128→10 | 1.05 ms | 0.63 ms | 1.7× |
| MLP ReLU 64→512→512→10 | 12.9 ms | 7.3 ms | 1.8× |
| MLP Tanh 64→128→128→10 | 2.43 ms | 0.76 ms | 3.2× |
| MLP GELU 64→128→128→10 | 1.43 ms | 0.78 ms | 1.8× |
| Dense 256 + LayerNorm | 2.00 ms | 0.56 ms | 3.6× |
| Dense 256 + BatchNorm | 2.04 ms | 0.57 ms | 3.6× |

- **Estadísticas de normalización**: Welford se reemplaza por dos pasadas con 8
  acumuladores (LayerNorm) y por un recorrido por filas (BatchNorm).
- **`exp`, `sigmoid`, `tanh`, `softmax` y GELU vectorizados**, con error relativo
  menor a 3e-7 en `exp` y `tanh`. AVX2 se detecta al ejecutar; sin él se usa la
  versión base, con el mismo resultado.
- **Optimizadores en una sola pasada in-place**, sin arrays temporales. Adam y
  AdamW además usan AVX2.
- **Autograd con menos trabajo**: los pesos y los datos se toman prestados en vez
  de copiarse, y no se calcula el gradiente de la entrada, que nadie usaba.
- **MatMul multihilo** para matrices grandes. Con redes de 1024 neuronas aporta
  entre 25 y 40 % en 2 núcleos; en las pequeñas no se activa.
- Predicción (256 muestras, red de 256): 0.67 → 0.61 ms, mejora pequeña.
### Added
- Variable de entorno `INTELLIVIUM_THREADS` (`1` desactiva los hilos).
- Gradient check numérico de todas las activaciones, LayerNorm y BatchNorm.
### Changed
- Las normas de gradiente (clipping y SAM) se acumulan en f64 en vez de Neumaier.
- `examples/bench.rs` mide solo el entrenamiento; antes incluía crear el modelo.
- Rust: `Tape` ahora tiene un lifetime (`Tape<'a>`), `value()` devuelve una vista y
  hay `param()` y `constant()` para registrar tensores sin copiarlos.
- Roadmap: la Fase 10 pasa de GPU a **Hardware modesto**. La prioridad es la CPU;
  `wgpu` queda solo en Exploración.
### Notes
- Mismos resultados que la 0.15.0: 60 configuraciones entrenadas con ambas
  versiones difieren como máximo en 3e-7 en la loss.
- Se probó un kernel MatMul propio en AVX2+FMA. Con un hilo no superó a
  `matrixmultiply`, así que no se incluye.

## [0.15.0] - 2026-12-23
### Performance
- **Welford en una pasada** para toda la estadística de normalización
  (LayerNorm fwd/bwd, BatchNorm bwd, column_stats): media y varianza a la vez
  en una sola pasada sobre los datos (antes dos).
  **Corrección (0.16.0):** no era una mejora de rendimiento. Al medirlo resultó
  unas 4 veces más lento que las dos pasadas; se retiró en la 0.16.0.
- **Suma compensada de Neumaier (Kahan mejorado)** en todas las reducciones
  críticas: las 5 losses (MSE/BCE/CCE/MAE/Huber) y las normas L2 globales de
  gradient clipping y SAM. Reduce el error de redondeo en sumas largas de f32.
- La corrección se mantiene exacta (gradient-check numérico en verde).
### Added
- **Benchmarks con Criterion** (`cargo bench -p neuroforge-core`): paso de
  entrenamiento de un MLP 64→128→128→10 y LayerNorm a varios anchos.
  Referencia (contenedor 2 cores, release): MLP ~876 µs/época (batch 64);
  LayerNorm 64/256/512 feats ≈ 244 µs / 1.98 ms / … por época.
  **Corrección (0.16.0):** Criterion se retiró después; el benchmark es
  `examples/bench.rs`, con `std::time` y sin dependencias.
- Test de precisión de la suma de Neumaier vs suma naïve.

## [0.14.0] - 2026-10-19
### Added
- **Fase 3.5 — Yogi** (`optimizer: "yogi"`, Zaheer et al. 2018). Variante de Adam
  que controla el crecimiento del segundo momento: `v = v - (1-β₂)·sign(v-g²)·g²`
  en vez del EMA exponencial, dando pasos efectivos más estables ante gradientes
  ruidosos. Combinable con SAM (`yogi` + `samRho`).
- Tests de Yogi (Rust y TS).
### Notes
- Con esto la **Fase 3.5 (Optimización Avanzada) queda completa** ✅: trait
  abierto + AdamW + Lion + SAM + Yogi.

## [0.13.0] - 2026-10-03
### Added
- **Fase 3.5 — SAM (Sharpness-Aware Minimization)** vía `samRho`. Envuelve al
  optimizador base con dos pasadas por batch: (1) perturba los pesos hacia el
  punto más adverso del vecindario (ε = ρ·g/‖g‖), (2) calcula el gradiente ahí
  y actualiza con él. Busca mínimos planos → mejor generalización. Combinable
  con cualquier optimizador (`adam` + `samRho`, `adamw` + `samRho`, etc.).
- Tests de SAM (Rust y TS).
### Changed
- `step()` refactorizado en helpers reutilizables (`fw_bw`, `apply_bn_updates`,
  `clip_scale`, `apply_all`) + `step_plain`/`step_sam`.

## [0.12.0] - 2026-09-12
### Added
- **Fase 3.5 — Optimizadores extensibles.** El optimizador pasa de un `enum`
  cerrado a un **`trait Optimizer` abierto**: implementar `step(...)` permite
  añadir un optimizador **sin editar el core**.
- **AdamW** (`optimizer: "adamw"`): Adam con weight decay **desacoplado**
  (`weightDecay`).
- **Lion** (`optimizer: "lion"`): momentum por signo; usa solo el primer momento
  (mitad del estado de Adam).
- Los built-in (SGD, Adam, AdamW, Lion) son structs que implementan el trait;
  `optimizer_from_name` los construye por nombre para el binding.
- Tests (Rust y TS) de convergencia con AdamW y Lion.
### Changed
- `TrainConfig.optimizer` ahora es `Box<dyn Optimizer>` (antes un enum). API de
  TS compatible: `optimizer: "sgd" | "adam" | "adamw" | "lion"`.

## [0.11.0] - 2026-08-16
### Performance
- **Backward optimizado (Fase 1)**: acumulación de gradientes **in-place** (`+=`)
  en vez de reasignar un array nuevo por operación, y `std::mem::take` del
  gradiente entrante en vez de clonarlo. Elimina ~2 asignaciones de tensor por
  operación en el bucle más caliente (corre en cada paso de entrenamiento).
- **Cinta con capacidad reservada**: `Tape::with_capacity` evita realocaciones
  de los `Vec` internos; el `Model` la usa dimensionada por nº de capas.
- La corrección se mantiene exacta (verificada por el gradient-check numérico
  contra diferencias finitas).
### Added
- `examples/bench.rs`: micro-benchmark reproducible del bucle de entrenamiento
  (`cargo run --release -p neuroforge-core --example bench`).

## [0.10.1] - 2026-08-13
### Added
- **Fase 1 — más utilidades de `Tensor`**: `Tensor.arange`, `Tensor.fromFlat`,
  `Tensor.oneHot`, `zipWith`, `isFinite`, `toFlat`.
- **Fase 1/2 — validaciones robustas**: el constructor de `Tensor` valida
  dimensiones y tamaño del buffer; `at()` valida el rango; `DataLoader` rechaza
  `batchSize` inválido; `TensorDataset.get()` valida el índice.
- Tests de todo lo anterior (`tensor.ts` y `data.ts` al 100% de cobertura).
### Notes
- `Data types` (sistema de dtypes) sigue pendiente a propósito: es un refactor
  del motor (f32 → multi-dtype con dispatch), no un patch.

## [0.10.0] - 2026-08-12
### Added
- **Fase 3 — Embedding** (`embedding(vocab, dim)`): tabla entrenable que mapea
  índices (pasados como f32) a vectores densos. Entrada (batch, L) -> salida
  (batch, L*dim). Backward por scatter-add sobre las filas usadas; save/load
  serializan la tabla.
- **Fase 1 — más operaciones de `Tensor`**: `clip`, `concatRows`, `concatCols`,
  `stack`, `sumAxis`, `meanAxis`, `softmaxRows`.
- Tests de Embedding (Rust y TS) y de las nuevas ops de Tensor (100% cobertura).
### Notes
- `Flatten`/`Reshape` no se implementan como capas todavía: en el motor 2D
  serían identidad; cobrarán sentido con el tensor N-D.
### Tests
- Cobertura de la rama Embedding de `importWeights` (cierra el hueco en `model.ts`).
- Cobertura completa de `importWeights`: casos de nº de capas distinto, tipo de
  capa distinto, y transferencia de una capa BatchNorm (cierra el hueco de
  cobertura en `model.ts`).


## [0.9.0] - 2026-08-11
### Added
- **Custom Dataset**: interfaz `Dataset` (`length` + `get(i)`) que cualquier
  fuente puede implementar (en memoria, generada, perezosa…). `DataLoader` ahora
  acepta cualquier `Dataset`, no solo `TensorDataset`.
- **`exportWeights()` / `importWeights()`**: variante solo-pesos de save/load.
  Transfiere parámetros entre modelos de la misma arquitectura (fine-tuning,
  weight sharing) con validación de nº y tipo de capas.
- Tests de dataset generado y de transferencia de pesos.
### Notes
- Con esto la **Fase 2 (Training) queda completa** ✅.

## [0.8.0] - 2026-08-07
### Added
- **BatchNorm** (`batchNorm(features)`): normalización por columna sobre el batch,
  con **estadísticas móviles** (running mean/var, momentum 0.1) al estilo PyTorch.
  En training usa stats del batch y actualiza las running; en `predict`/`evaluate`
  usa las running (inferencia estable e independiente del batch).
- `save`/`load` serializan también las running stats de BatchNorm, así que un
  modelo cargado infiere idéntico.
- Tests (Rust y TS) de BatchNorm: entrena, actualiza running stats y round-trip.

## [0.7.1] - 2026-08-03
### Added
- **Mejoras de Fase 1 — más operaciones de `Tensor`** (solo JS, sin tocar el motor):
  - Factories: `Tensor.zeros`, `ones`, `full`, `eye`.
  - Aritmética elemento a elemento con broadcasting de vector fila/columna y
    escalares: `add`, `sub`, `mul`, `scale`, `addScalar`, `neg`, `map`.
  - `matmul` (utilidad en JS, con verificación de shapes).
  - Reducciones: `sum`, `mean`, `max`, `min`, `argmaxRows`.
  - Utilidades: `clone`, `equals` (con tolerancia).
- Tests de todo lo anterior (`tensor.ts` al 100% de cobertura).

## [0.7.0] - 2026-07-25
### Added
- **Fase 3 — comienzo de la biblioteca neural.** El modelo pasa de una lista de
  capas densas a un sistema de capas (`Layer`), habilitando capas sin pesos y de
  normalización dentro del `Sequential`.
- **Dropout** (`dropout(p)`): inverted dropout, activo solo en entrenamiento;
  en `predict`/`evaluate` es identidad.
- **LayerNorm** (`layerNorm(features)`): normalización por muestra con gamma/beta
  entrenables (backward vectorizado, media~0 y var~1 por fila).
- `save`/`load` ahora serializan el tipo de capa (`kind`) y sus parámetros.
- Tests (Rust y TS) de Dropout y LayerNorm.
### Changed
- API interno del núcleo: `Model` contiene `Vec<Layer>` en vez de `Vec<Dense>`.
  El API público de TS es compatible (dense/dropout/layerNorm).

## [0.6.0] - 2026-07-23
### Added
- **Nuevas activaciones**: `leakyrelu`, `elu`, `gelu` (aprox. sigmoide).
- **Nuevas losses**: `mae` (L1) y `huber` (smooth L1).
- **Tensor views**: `reshape` (comparte buffer, admite `-1`), `transpose`,
  `slice` y `row` (vistas), y `at(i, j)`.
- Tests (Rust y TS) para las nuevas activaciones, losses y vistas.
### Notes
- Con esto la **Fase 1** queda completa salvo el sistema de múltiples dtypes
  (el motor es f32 a propósito, el estándar en ML).

## [0.5.0] - 2026-07-11
### Added
- **Validación durante el entrenamiento**: `model.fit(x, y, opts, { x, y })`
  devuelve `history`, `valHistory`, `bestEpoch`, `bestLoss` y `stoppedEarly`.
- **Early stopping** por paciencia (`patience`, `minDelta`).
- **Checkpoints**: `restoreBest` restaura los pesos de la mejor época al terminar.
- **`model.evaluate(x, y, loss)`**: calcula la loss sin entrenar.
- **`TensorDataset`** (con `select` y `split` determinista) y **`DataLoader`**
  (iterable por lotes, con shuffle opcional).
- En Rust: `Model::train_with_validation`, `Model::evaluate` y `TrainResult`.

## [0.4.0] - 2026-07-08
### Added
- **Softmax** (activación por filas, estable) y **Categorical Cross-Entropy (CCE)**:
  habilita clasificación **multiclase** (`loss: "cce"`, capa final `"softmax"`).
- **Gradient clipping** por norma L2 global (`gradClip`).
- **Learning-rate scheduler**: decaimiento exponencial por época (`lrDecay`).
- Tests (Rust y TS) de clasificación de 3 clases con softmax + CCE.

## [0.3.0] - 2026-07-05
### Added
- **Entrenamiento por mini-batches**: opción `batchSize` (barajado Fisher-Yates
  por época); `0`/ausente = batch completo.
- **`save` / `load` de modelos**: `model.save()` devuelve un estado JSON-friendly
  (arquitectura + pesos) y `Model.load(state)` lo reconstruye. En Rust:
  `Model::set_weights` y `Activation::as_str`.
- Tests nuevos (Rust y TS) para mini-batches y round-trip de save/load.

## [0.2.1] - 2026-07-05
### Fixed
- Release: se eliminó la doble publicación de sub-paquetes en `release.yml`
  (el loop manual + `napi prepublish` chocaban → error 403 "already published").
  Ahora `napi prepublish` (vía `prepublishOnly`) publica los sub-paquetes y fija
  las `optionalDependencies`, y `npm publish` sube el paquete principal.
### Changed
- **Renombrado de NeuroForge a Intellivium.** El paquete npm es `intellivium`
  (sin scope). El repo también pasó de `NeuroForge` a `Intellivium`.
- **Relicenciado a Apache-2.0** (antes propietario).
- Publicación multiplataforma vía GitHub Actions (`release.yml`): binarios
  prebuilt por plataforma como sub-paquetes `intellivium-<triple>`.
- El binding nativo se genera en la raíz como `index.cjs` + `.node`.
- Build del SDK con **tsup** (bundle dual ESM + CJS + tipos).
- Binding nativo emitido como `index.cjs` (evita choque con `"type": "module"`).
- Carga perezosa del addon + más tests unitarios (coverage de `index`/`layers`/`tensor` al 100%).

### Planeado
- Mini-batches y data loaders, save/load de modelos, capas Conv/RNN.

## [0.2.0] - 2026-06-24
### Added
- Optimizador **Adam** (con estado de momentos por capa).
- Loss **BCE** (binary cross-entropy) con clamp por estabilidad numérica.
- API de entrenamiento por configuración: `optimizer` ("sgd"|"adam") y
  `loss` ("mse"|"bce"), más hiperparámetros de Adam (`beta1`, `beta2`, `eps`).
- Test de convergencia XOR con Adam + BCE (Rust).
### Changed
- `Model.train` ahora recibe `TrainConfig` (Rust) / `TrainOptions` (TS) en vez de
  `(epochs, lr)`. **Breaking** respecto a 0.1.0 (aún sin publicar en npm).

## [0.1.0] - 2026-06-23
### Added
- Motor de autograd reverse-mode sobre tape (matmul, add+broadcast, relu, sigmoid, tanh, mse).
- Capa `Dense` (init He), `Model` secuencial, SGD.
- Bindings N-API (`neuroforge-napi`) y API TypeScript (`tensor`, `dense`, `Model`).
- Tests: gradient check + convergencia XOR (Rust), tests de `Tensor` y `Model` (Vitest).
- Tooling: Biome (lint/format), Vitest + coverage v8, CI en GitHub Actions.
