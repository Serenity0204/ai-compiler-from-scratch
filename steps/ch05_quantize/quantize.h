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

// ---- chapter 22: large language models need more than one maximum per value ----

struct Ranges {
  std::map<int, float> max_abs;                     // by value id, as returned by calibrate()
  std::map<int, std::vector<float>> feature_max;    // values that get one scale per feature
};
Graph quantize_graph(const Graph& g, const Ranges& ranges);

struct QuantOptions {
  bool per_feature = false;  // one scale per feature wherever the operators allow it
  double keep = 1.0;         // around a Gelu, this share of all numbers must fit; the rest is cut off
};
// Implemented in ch22_llm_quant/measure_ranges.cpp. With the default options: the same as calibrate().
std::vector<int> values_with_feature_scales(const Graph& g);
Ranges measure_ranges(const Graph& g, const std::vector<Tensor>& samples, const QuantOptions& options);

// True for ops that can run on the accelerator (once quantized).
bool npu_supports(OpKind op);

}  // namespace tnpu
