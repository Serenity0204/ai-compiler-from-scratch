# TinyNPU

[中文教程从这里开始](docs/ch00_overview.md)

An AI compiler and runtime written from scratch in C++17, together with the accelerator it targets.
It takes a PyTorch model, optimizes and quantizes it, compiles it to instructions for a small
simulated NPU, and runs it. The C++ code has no third-party dependencies.

The project doubles as a 15-chapter beginner tutorial (in Simplified Chinese) with illustrations,
hand-worked examples, a runnable demo per chapter, and exercises with answers.

![Compilation pipeline](docs/images/ch00_journey.svg)

## Quick start

Requires a C++17 compiler and CMake 3.16+. Trained models and sample images are included.
Run the commands from the repository root.

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build -j4

./build/tnc models/cnn.tgraph -o build/cnn.tnpu   # compile
./build/tnrun build/cnn.tnpu --profile            # run 200 MNIST images
```

## What the compiler does

| Stage | Techniques | Code | Chapter |
|---|---|---|---|
| Front end | `torch.fx` export, importer, SSA graph IR, shape inference, verifier | `graph`, `importer` | [01](docs/ch01_tensor_and_graph.md), [02](docs/ch02_import.md) |
| Reference | float and int8 interpreters used as test oracles | `interpreter` | [03](docs/ch03_interpreter.md) |
| Graph optimization | constant folding, CSE, DCE, Conv-BatchNorm folding, NCHW to NHWC conversion | `passes` | [04](docs/ch04_graph_optimization.md) |
| Quantization | symmetric int8 post-training quantization, per-channel weights, fixed-point requantization | `quantize` | [05](docs/ch05_quantization.md) |
| Fusion | chains of Conv / Gemm + Relu / Add / Pool, activation folded into the output clamp | `fusion` | [07](docs/ch07_fusion.md) |
| Memory planning | liveness analysis; naive, first-fit and greedy-by-size placement; lower bound | `memory_planner` | [08](docs/ch08_memory_planning.md) |
| Tiling | back-propagated regions with halos, cost-model search, double buffering | `tiling` | [09](docs/ch09_tiling.md) |
| Code generation | instruction selection, RAW / WAR / WAW dependency analysis | `codegen` | [10](docs/ch10_codegen.md) |
| Scheduling | graph order for low peak memory (DP), critical-path list scheduling, minimal waits | `scheduler` | [11](docs/ch11_scheduling.md) |
| Runtime | `.tnpu` program format, session API, profiler; independent of the compiler | `program`, `runtime` | [12](docs/ch12_runtime.md) |
| MLIR bridge | export to `linalg` on tensors, lowered to native code with `mlir-opt` (optional) | `mlir_export` | [13](docs/ch13_mlir.md) |

## The target

![TinyNPU](docs/images/ch06_chip.svg)

A 16x16 int8 systolic array (MXU), a 16-lane vector unit (VPU) and a DMA engine share 32 KB of
software-managed scratchpad memory. The engines run in parallel and synchronize only through
completion counters, so the compiler is responsible for correct synchronization. The simulator
models function and timing, and a vector-clock race detector checks every compiled program.
See [chapter 06](docs/ch06_accelerator.md).

## Results

Each row adds one optimization. One 28x28 image, default hardware; reproduce with `./build/ch14_benchmark`.

| CNN (5 conv layers with a residual connection) | Cycles | Speedup | DRAM traffic | Activation memory | MXU busy |
|---|---:|---:|---:|---:|---:|
| baseline | 68,265 | 1.00x | 266,402 B | 112,192 B | 41.6% |
| + operator fusion | 44,581 | 1.53x | 104,226 B | 30,656 B | 63.8% |
| + memory planning | 44,581 | 1.53x | 104,226 B | 28,224 B | 63.8% |
| + parallel engines | 42,949 | 1.59x | 104,226 B | 28,224 B | 66.2% |
| + double buffering, list scheduling | 31,891 | 2.14x | 135,866 B | 28,224 B | 94.6% |

The MLP improves by only 1.01x (15,595 to 15,374 cycles). Its time goes into loading 100 KB of
weights that are used once each, which none of these optimizations can avoid.

| Accuracy on the 10,000 MNIST test images | PyTorch float32 | TinyNPU int8 |
|---|---:|---:|
| MLP | 97.93% | 97.93% |
| CNN | 99.14% | 99.15% |

## Testing

- The float interpreter matches PyTorch to about 1e-7 on both models.
- Compiled programs must match the int8 interpreter **bit for bit**: both models with all 36
  combinations of compiler options, and 200 random models with 4 configurations each.
- Every pass is followed by the IR verifier, and every program is checked for data races.
- `cmake -DTNPU_SANITIZE=ON` builds with AddressSanitizer and UndefinedBehaviorSanitizer.

## Limitations

- Cycle counts come from this project's own simplified model. It is not calibrated against real
  silicon, so the numbers are only meaningful relative to each other.
- 11 operators, static shapes, batch size 1, one input and one output.
- The input features of a fully connected layer are not tiled. A layer that is too large for the
  scratchpad is rejected with an error.

## Repository layout

```
include/tnpu/  src/   the compiler, the runtime and the simulator
apps/                 tnc (compiler) and tnrun (runtime) command line tools
examples/             one demo per chapter
tests/                unit tests, option matrix, random models
tools/                PyTorch training and export, MLIR lowering script
models/               trained models and sample MNIST images
docs/                 the tutorial; docs/figures contains the scripts that draw the illustrations
```

PyTorch is needed only to train or export models (`tools/train.py`, `tools/export.py`), and
LLVM/MLIR 18 only for `tools/mlir/run.sh`.
