# TinyNPU

A small AI compiler and runtime written from scratch in C++17 (standard library only),
targeting a simulated neural-network accelerator. Work in progress, built chapter by chapter.

```bash
cmake -S . -B build && cmake --build build && ctest --test-dir build
./build/ch01_graph
```

| Chapter | Topic | Status |
|---|---|---|
| [00](docs/ch00_overview.md) | What an AI compiler does (Chinese) | done |
| [01](docs/ch01_tensor_and_graph.md) | Tensors and the graph IR (Chinese) | done |
| 02 - 14 | Import, optimization, quantization, simulator, fusion, memory, tiling, codegen, scheduling, runtime, MLIR | planned |
