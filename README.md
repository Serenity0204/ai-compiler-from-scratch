# TinyNPU

**[在网站上阅读中文教程](https://serenity0204.github.io/ai-compiler-from-scratch/)** (or [read it in this repository](steps/ch00_overview/README.md))

An AI compiler and runtime written from scratch in C++17, together with the accelerator it targets.
It takes a PyTorch model, optimizes and quantizes it, compiles it to instructions for a small
simulated NPU, and runs it. The C++ code has no third-party dependencies.

The project doubles as a 15-chapter beginner tutorial (in Simplified Chinese) with illustrations,
hand-worked examples, a runnable demo per chapter, and exercises with answers.
An advanced part (chapters 15 to 23) teaches the same compiler to compile Transformers, up to the real
GPT-2 with 124 million parameters. Chapters 0 to 23 also have a narrated video of 10 to 15 minutes each on
the website (Chinese; the voice is computer-generated). An optional hardware part (chapters 24 to 31, text only)
replaces the simulator with a synthesizable circuit that runs the same programs, including a GPT.

![Compilation pipeline](steps/ch00_overview/images/ch00_journey.svg)

## Quick start

Requires a C++17 compiler and CMake 3.16+. Trained models and sample images are included.
Run the commands from the repository root. `--single-branch` skips the tutorial videos
(several hundred MB), which live on their own branch.

```bash
git clone --single-branch https://github.com/Serenity0204/ai-compiler-from-scratch.git
cd ai-compiler-from-scratch

cmake -S . -B build
cmake --build build -j
ctest --test-dir build -j4

./build/tnc models/cnn.tgraph -o build/cnn.tnpu   # compile
./build/tnrun build/cnn.tnpu --profile            # run 200 MNIST images
```

The optional hardware chapters (24 to 31) build the accelerator itself in SystemVerilog. They need
[Verilator](https://verilator.org) (`apt install verilator`) and are left out without it. With
`pip install yowasp-yosys`, `python tools/synth.py` turns every circuit into logic gates, and
`cmake -DTNPU_GATES=ON` runs the same tests on those gates.

A GPT is compiled and run by `tngpt`; see [chapter 23](steps/ch23_llm_performance/README.md):

```bash
./build/tngpt "ROMEO:"                                            # a small GPT, included
python3 steps/ch21_gpt2/download.py                               # GPT-2 124M, 548 MB, needs numpy
./build/tngpt --model gpt2 "The capital of France is"
```

**Looking for the code without the tutorial?** [`project/`](project/README.md) contains the same compiler, runtime
and simulator as one ordinary C++ project (`src/`, `apps/`, `tests/`).

## What the compiler does

| Stage | Techniques | Code | Chapter |
|---|---|---|---|
| Front end | `torch.fx` export, importer, SSA graph IR, shape inference, verifier | `graph`, `importer` | [01](steps/ch01_graph/README.md), [02](steps/ch02_import/README.md) |
| Reference | float and int8 interpreters used as test oracles | `interpreter` | [03](steps/ch03_interpreter/README.md) |
| Graph optimization | constant folding, CSE, DCE, Conv-BatchNorm folding, NCHW to NHWC conversion | `passes` | [04](steps/ch04_passes/README.md) |
| Quantization | symmetric int8 post-training quantization, per-channel weights, fixed-point requantization | `quantize` | [05](steps/ch05_quantize/README.md) |
| Fusion | chains of Conv / Gemm + Relu / Add / Pool, activation folded into the output clamp | `fusion` | [07](steps/ch07_fusion/README.md) |
| Memory planning | liveness analysis; naive, first-fit and greedy-by-size placement; lower bound | `memory_planner` | [08](steps/ch08_memory/README.md) |
| Tiling | back-propagated regions with halos, cost-model search, double buffering | `tiling` | [09](steps/ch09_tiling/README.md) |
| Code generation | instruction selection, RAW / WAR / WAW dependency analysis | `codegen`, `dependencies` | [10](steps/ch10_codegen/README.md) |
| Scheduling | graph order for low peak memory (DP), critical-path list scheduling, minimal waits | `scheduler` | [11](steps/ch11_schedule/README.md) |
| Runtime | `.tnpu` program format, session API, profiler; independent of the compiler | `program`, `runtime` | [12](steps/ch12_runtime/README.md) |
| MLIR bridge | export to `linalg` on tensors, lowered to native code with `mlir-opt` (optional) | `mlir_export` | [13](steps/ch13_mlir/README.md) |
| Reference GPT | GPT-2 architecture in 250 lines of plain C++, scores match PyTorch | `tiny_gpt`, `attention` | [15](steps/ch15_transformer/README.md) |
| Attention | `scaled_dot_product_attention` decomposed into matrix products and a causal softmax | `attention_kernels` | [16](steps/ch16_attention/README.md) |
| Matrix products | Run as 1x1 convolutions, also when both operands are computed at run time; transposes removed by swapping operands | `passes`, `quantize` | [17](steps/ch17_matmul/README.md) |
| Nonlinear ops | Softmax, Gelu and LayerNorm in pure integer arithmetic, as three VPU instructions | `softmax_i8`, `layer_norm_i8` | [18](steps/ch18_nonlinear/README.md) |
| Complete GPT | Multi-head split / concat as zero-copy views, value bias moved behind the attention, character-level GPT that writes Shakespeare | `views`, `move_value_bias`, `gpt_graph` | [19](steps/ch19_mini_gpt/README.md) |
| KV cache | Prefill and decode programs that share weights, caches and scales; position register; in-place cache updates | `append`, `cached_gpt` | [20](steps/ch20_kv_cache/README.md) |
| GPT-2 124M | Official weights, BPE tokenizer in C++, larger chip, compile time from 15 s to 1.1 s | `bpe`, `nearest_dependencies`, `download.py` | [21](steps/ch21_gpt2/README.md) |
| LLM quantization | One scale per feature, centered output layer, percentile clipping: GPT-2 perplexity 102,752 → 53.6 (float32: 54.1) | `measure_ranges`, `center_head`, `perplexity` | [22](steps/ch22_llm_quant/README.md) |
| Performance analysis | Roofline model, compute-bound prefill and bandwidth-bound decode, chip variations, ablation | `model_shape` | [23](steps/ch23_llm_performance/README.md) |

## The target

![TinyNPU](steps/ch06_simulator/images/ch06_chip.svg)

A 16x16 int8 systolic array (MXU), a 16-lane vector unit (VPU) and a DMA engine share 32 KB of
software-managed scratchpad memory. The engines run in parallel and synchronize only through
completion counters, so the compiler is responsible for correct synchronization. The simulator
models function and timing, and a vector-clock race detector checks every compiled program.
See [chapter 06](steps/ch06_simulator/README.md).

### The circuit

Chapters 24 to 31 implement the same chip in synthesizable SystemVerilog. The runtime talks to both
through one interface, so compiled programs run on either without a change.

| Block | Design | Chapter |
|---|---|---|
| Basics | clock, registers, pipelines, ready/valid; requantization | [24](steps/ch24_rtl_basics/README.md) |
| Array | 16x16 weight-stationary systolic array with two sets of weights | [25](steps/ch25_systolic/README.md) |
| Scratchpad | 32 KB in 4 banks, 7 ports, unaligned 16-byte accesses, fair arbiter | [26](steps/ch26_spm/README.md) |
| Matrix unit | address generation, padding, accumulators, per-channel requantization | [27](steps/ch27_mxu/README.md) |
| DMA | AXI4 master with bursts and several open requests; DRAM model and protocol checker in C++ | [28](steps/ch28_dma_axi/README.md) |
| Vector unit | add, relu, max and average pooling, 16 lanes | [29](steps/ch29_vpu/README.md) |
| Whole chip | AXI4-Lite registers, instruction fetch, three queues, completion counters | [30](steps/ch30_chip/README.md) |
| Nonlinear unit | softmax, Gelu, LayerNorm; iterative division and square root | [31](steps/ch31_rtl_gpt/README.md) |

## Results

Each row adds one optimization. One 28x28 image, default hardware; reproduce with `./build/ch14_compiler`.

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

### GPT-2 124M

A larger configuration of the same chip: 64x64 MXU, 64 VPU lanes, 1 MB of scratchpad, 64 bytes of
DRAM per cycle. The weights are not in this repository:

```bash
pip install numpy
python3 steps/ch21_gpt2/download.py       # 548 MB
./build/ch22_llm_quant                    # perplexity, then GPT-2 writes text on the simulated chip
```

| Perplexity on 12 x 256 tokens of WikiText-2 (lower is better) | |
|---|---:|
| float32 | 54.06 |
| int8, one scale per value | 102,751.71 |
| + one scale per feature | 318.46 |
| + centered output layer | 70.06 |
| + clipping around Gelu at the 99.99th percentile | 53.56 |

The last value and float32 are equal within the noise of such a short text.

| Speed (simulated; no weights needed: `./build/ch23_llm_performance`) | Cycles | MXU busy | DMA busy |
|---|---:|---:|---:|
| prefill, 64 tokens at once | 2,562,960 | 55.1% | 75.8% |
| decode, one token | 2,168,337 | 7.6% | 99.2% |

Decoding is limited by DRAM bandwidth: four times as many multipliers make it 1.01x as fast, twice
the bandwidth 1.85x.

### On the circuit

Same programs, same bytes, simulated with Verilator. The chip has about 587,000 logic gates and 52 KB of memory.

| Cycles | Simulator | Circuit | Circuit, compiled with measured costs |
|---|---:|---:|---:|
| CNN, one image | 31,891 | 40,074 | 37,380 |
| mini GPT, prefill 16 tokens | 66,502 | 86,567 | 76,901 |
| mini GPT, decode one token | 66,167 | 80,268 | 82,692 |

## Testing

- The float interpreter matches PyTorch to about 1e-7 on both models.
- Compiled programs must match the int8 interpreter **bit for bit**: both models with all 36
  combinations of compiler options, and 200 random models with 4 configurations each.
- 100 random multi-head attention models with 4 configurations each are bit-exact as well, and a trained
  attention layer answers all 4,935 questions of its demo correctly after quantization.
- Random GPTs with random compiler options are bit-exact with and without a KV cache, also when a few
  features are hundreds of times larger than the others.
- The float GPT-2 matches the scores of PyTorch to 0.001. The tokenizer gives the same ids as Hugging
  Face `tokenizers` on more than 600,000 tokens.
- The cycle counts of the MLP and the CNN are pinned by a test.
- Every pass is followed by the IR verifier, and every program is checked for data races.
- The circuits are compared with the C++ functions they replace, with random inputs and random pauses. All of
  them pass lint without a warning and can be synthesized, and the synthesized gates pass the same tests.
- On the whole chip, random CNNs, random GPTs, the MLP, the CNN and the mini GPT are bit-exact with the simulator.
- `cmake -DTNPU_SANITIZE=ON` builds with AddressSanitizer and UndefinedBehaviorSanitizer.

## Limitations

- Cycle counts come from this project's own simplified model unless stated otherwise. The circuit needs
  21% to 33% more cycles; `HwConfig::measured` uses costs measured on the circuit. Nothing is calibrated
  against real silicon.
- The circuit is synthesized with Yosys to generic logic gates. There is no layout, no timing analysis and
  no power estimate. GPT-2 runs only on the simulator, in a larger configuration.
- Static shapes and batch size 1. A GPT has a fixed maximum length, chosen when it is compiled.
- The input features of a fully connected layer are not tiled. A layer that is too large for the
  scratchpad is rejected with an error.

## Repository layout

```
steps/chNN_*/   one folder per tutorial step: its text (README.md), its modules, a demo and figures
steps/common/   helpers shared by several demos, SVG output
tests/          unit tests, option matrix, random models
models/         trained models and sample MNIST images
project/        the code of chapters 1 to 23 as an ordinary C++ project, generated from steps/
tools/          scripts that draw the figures, make the videos, check the steps and build the website
```

The code is edited only in `steps/`; `tools/make_project.py` writes `project/` from it, and CI checks that both
contain the same code and compile models to the same bytes. A step includes earlier steps (`#include "ch01_graph/graph.h"`),
never later ones, so the folders can be read in order. The complete compiler is assembled in
`steps/ch14_compiler`, which also contains the command line tool `tnc`; `tnrun` is in
`steps/ch12_runtime` and `tngpt` in `steps/ch23_llm_performance`.

PyTorch is needed only to train or export models (`train.py` and `export.py` in `steps/ch02_import`), and
LLVM/MLIR 18 only for `steps/ch13_mlir/run.sh`.
