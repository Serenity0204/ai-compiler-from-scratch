# TinyNPU

An AI compiler and runtime written from scratch in C++17, together with a simulator of the accelerator
it targets. It takes a PyTorch model, optimizes and quantizes it to int8, compiles it to instructions,
and runs them. It compiles image models as well as GPTs, up to GPT-2 with 124 million parameters.
The C++ code has no third-party dependencies.

## Quick start

Requires a C++17 compiler and CMake 3.16+. Trained models and sample images are included.
Run the commands from this folder.

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build -j4

./build/tnc models/cnn.tgraph -o build/cnn.tnpu   # compile an image model
./build/tnrun build/cnn.tnpu --profile            # run it on 200 MNIST images
./build/tngpt "ROMEO:"                            # a small GPT writes Shakespeare
```

GPT-2 has to be downloaded first (548 MB; the script needs numpy):

```bash
python3 scripts/download_gpt2.py
./build/tngpt --model gpt2 --profile "The capital of France is"
```

`--help` lists the options of every program.

## How it works

```
PyTorch model -> frontend \
                           graph -> passes -> quantize -> backend -> program -> runtime -> hardware
GPT weights   -> llm      /                   (int8)      |                                (simulator)
                                                          fusion, tiling, memory planning,
                                                          code generation, scheduling
```

| Folder | Contents |
|---|---|
| `src/ir` | tensors, SSA graph, shape inference, verifier |
| `src/frontend` | reads models exported from PyTorch with `torch.fx`, and images |
| `src/passes` | constant folding, CSE, DCE, Conv-BatchNorm folding, NCHW to NHWC, transpose removal |
| `src/quantize` | calibration, per-channel and per-feature int8, integer softmax, Gelu and LayerNorm |
| `src/backend` | operator fusion, tiling with a cost model, memory planning, code generation, dependency analysis, list scheduling |
| `src/compiler` | runs all stages; compiles several programs that share weights and a KV cache |
| `src/hardware` | instruction set, functional and timing simulator, race detector |
| `src/runtime` | program format and session; does not depend on the compiler |
| `src/llm` | GPT graphs, KV cache, BPE tokenizer, text generation, perplexity, performance model |
| `src/interpreter` | float and int8 interpreters: the expected results for everything else |
| `src/reference` | a small GPT in plain C++ that the graph version is compared with |
| `src/mlir` | export to MLIR (`linalg` on tensors) |
| `apps` | the programs `tnc`, `tnrun` and `tngpt` |
| `tests` | unit tests, all combinations of compiler options, random models |
| `scripts` | training, export and download (Python) |

The accelerator has a 16x16 int8 systolic array (MXU), a 16-lane vector unit (VPU) and a DMA engine that
share 32 KB of software-managed scratchpad memory. The engines run in parallel and synchronize only
through completion counters, so the compiler is responsible for correct synchronization.

## Results

One 28x28 image on the CNN, each row adds one optimization:

| | Cycles | Speedup | DRAM traffic | MXU busy |
|---|---:|---:|---:|---:|
| baseline | 68,265 | 1.00x | 266,402 B | 41.6% |
| + operator fusion | 44,581 | 1.53x | 104,226 B | 63.8% |
| + memory planning, parallel engines | 42,949 | 1.59x | 104,226 B | 66.2% |
| + double buffering, list scheduling | 31,891 | 2.14x | 135,866 B | 94.6% |

| Accuracy on 10,000 MNIST test images | PyTorch float32 | TinyNPU int8 |
|---|---:|---:|
| MLP | 97.93% | 97.93% |
| CNN | 99.14% | 99.15% |

| GPT-2 124M, perplexity on 12 x 256 tokens of WikiText-2 (lower is better) | |
|---|---:|
| float32 | 54.06 |
| int8, one scale per value | 102,751.71 |
| int8 with one scale per feature, centered output layer and clipping | 53.56 |

GPT-2 runs on a larger configuration of the chip (64x64 MXU, 1 MB scratchpad): 2,562,960 cycles to read
64 tokens, 2,168,337 to write one. The KV cache and the weights are shared by both programs.

## Correctness

- Compiled programs match the int8 interpreter **bit for bit**: the MLP and the CNN with all 36 combinations
  of compiler options, 200 random image models, random attention layers and random GPTs with and without a KV cache.
- The float interpreter matches PyTorch to about 1e-7 on the MLP and the CNN.
- Every pass is followed by the IR verifier, and every program is checked for data races.
- `cmake -DTNPU_SANITIZE=ON` builds with AddressSanitizer and UndefinedBehaviorSanitizer.

## Limitations

- Cycle counts come from a simplified model of the chip. They are not calibrated against real silicon.
- Static shapes and batch size 1. A GPT has a fixed maximum length, chosen when it is compiled.
- The input features of a fully connected layer are not tiled. A layer that is too large for the scratchpad
  is rejected with an error.

## About this folder

The files are generated from the [step-by-step version](../README.md) of this project, which explains every
part of the code in a separate chapter (in Simplified Chinese). This
[table](https://serenity0204.github.io/ai-compiler-from-scratch/files/) shows which file belongs to which chapter. Edit `steps/` there and run
`python tools/make_project.py`; the code is the same, line by line.
