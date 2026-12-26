// quantize.h - Post-training static quantization: f32 graph -> int8 graph.
#pragma once

#include <map>
#include <vector>

#include "ch01_graph/graph.h"

namespace tnpu {

// Largest absolute value each activation reaches on the calibration inputs, by value id.
// A sample is the first graph input. Caches (chapter 20) are empty at the beginning.
std::map<int, float> calibrate(const Graph& g, const std::vector<Tensor>& samples);

// Returns a new graph in which every op the accelerator supports works on int8.
// Quantize / Dequantize nodes are inserted at the borders. Unsupported ops stay f32.
// The input graph must already be optimized (NHWC, no BatchNorm).
Graph quantize_graph(const Graph& g, const std::map<int, float>& max_abs);

// True for ops that can run on the accelerator (once quantized).
bool npu_supports(OpKind op);

}  // namespace tnpu
