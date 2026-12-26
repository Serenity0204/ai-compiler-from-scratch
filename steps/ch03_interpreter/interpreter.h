// interpreter.h - Executes a Graph directly, one node at a time, on the host CPU.
//
// It is slow and simple on purpose: it is the "answer key" that every optimized
// version of the program is compared against.
#pragma once

#include <map>
#include <vector>

#include "ch01_graph/graph.h"

namespace tnpu {

// A 4-D activation viewed as height x width x channels, for either layout.
// Element (h, w, c) lives at index h*stride_h + w*stride_w + c*stride_c.
struct ActivationView {
  int height, width, channels;
  int64_t stride_h, stride_w, stride_c;
};
ActivationView view_activation(const Shape& shape, Layout layout);

// Evaluates one node. inputs[i] is the tensor for node.inputs[i].
Tensor eval_node(const Graph& g, const Node& node, const std::vector<const Tensor*>& inputs);

// Runs the whole graph. Returns the tensor of every value computed on the way,
// keyed by value id (quantization uses the intermediate ones).
std::map<int, Tensor> run_graph_all(const Graph& g, const std::vector<Tensor>& inputs);

// Runs the whole graph and returns only its first output.
Tensor run_graph(const Graph& g, const std::vector<Tensor>& inputs);

// int8 kernels, implemented in interpreter_int8.cpp (chapter 5).
Tensor eval_node_int8(const Graph& g, const Node& node, const std::vector<const Tensor*>& inputs);

// MatMul and CausalSoftmax, f32 and int8, implemented in attention_kernels.cpp (chapter 16).
Tensor eval_attention_node(const Graph& g, const Node& node, const std::vector<const Tensor*>& inputs);

// Gelu and LayerNorm, f32 and int8, implemented in nonlinear_kernels.cpp (chapter 18).
Tensor eval_nonlinear_node(const Graph& g, const Node& node, const std::vector<const Tensor*>& inputs);

// Slice and Concat for any dtype, implemented in views.cpp (chapter 19).
Tensor eval_view_node(const Graph& g, const Node& node, const std::vector<const Tensor*>& inputs);

// Append for any dtype, implemented in append.cpp (chapter 20).
Tensor eval_append_node(const Graph& g, const Node& node, const std::vector<const Tensor*>& inputs);

}  // namespace tnpu
