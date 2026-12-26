// model_shape.h - Compiles a GPT for measuring its speed, without the real weights.
//
// The time a program takes depends only on the shapes, not on the numbers inside. So we can fill
// the weights with nonsense, skip calibration, and try many chips in a few seconds.
#pragma once

#include "ch01_graph/graph.h"
#include "ch19_mini_gpt/gpt_weights.h"

namespace tnpu {

GptWeights gpt2_shape();                      // 12 layers, 12 heads, width 768: 124M parameters
GptWeights small_shape();                     // the same structure, but quick to compile (for tests)

// An optimized int8 graph. All ranges are 1. Every value that can has one scale per feature.
Graph graph_for_timing(Graph float_graph);

}  // namespace tnpu
