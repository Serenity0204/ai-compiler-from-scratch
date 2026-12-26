// graph.h - The compiler's intermediate representation (IR): a computation graph.
//
// A Graph is made of two kinds of things:
//   Value : a tensor flowing through the graph (graph input, constant, or result of a node)
//   Node  : an operation that reads some Values and defines exactly one new Value
//
// Every Value is defined once and never modified afterwards (SSA form).
// Values are referred to by integer id = index into Graph::values.
#pragma once

#include <string>
#include <vector>

#include "ch01_graph/tensor.h"

namespace tnpu {

enum class OpKind {
  Conv2D,     // inputs: x, weight, bias
  Gemm,       // inputs: x, weight [out, in], bias. x is implicitly flattened to [1, in]
  BatchNorm,  // inputs: x, scale, bias, mean, var
  Relu,
  MaxPool,
  AvgPool,
  Add,        // element-wise, both inputs have the same shape
  Flatten,
  Transpose,
  Softmax,    // over the last dimension
  Identity,   // e.g. Dropout in inference mode
  Quantize,   // f32 -> i8
  Dequantize, // i8 -> f32
  // Added in chapters 16 to 18, for Transformers:
  MatMul,        // inputs: a [T, D], b [S, D], optional bias [S]. Result [1, T, S] = alpha * a * b^T + bias
  CausalSoftmax, // softmax of every row, where row t only sees the columns 0..t
  Gelu,          // element-wise, a smooth Relu
  LayerNorm,     // inputs: x, gain [D], shift [D]. Every row gets mean 0 and variance 1 first
  // Added in chapter 19. They only describe where data is, nothing is computed:
  Slice,         // `length` rows (axis 1) or features (axis 2) of a sequence, starting at `begin`
  Concat         // several sequences side by side, along the features
};

const char* op_name(OpKind op);
bool op_from_name(const std::string& name, OpKind& out);

// Memory order of a 4-D activation tensor.
//   NCHW (PyTorch default): conv weights are stored as [O, I, H, W]
//   NHWC (our accelerator): conv weights are stored as [O, H, W, I]
enum class Layout { NCHW, NHWC };

// Attributes of all operators, merged in one struct. Each op uses only a few fields.
struct Attrs {
  int kernel = 1;                       // MaxPool / AvgPool (square window)
  int stride = 1;                       // Conv2D / pools
  int pad = 0;                          // Conv2D / pools (same on all 4 sides)
  float eps = 1e-5f;                    // BatchNorm / LayerNorm
  Layout layout = Layout::NCHW;         // Conv2D / BatchNorm / pools
  std::vector<int> perm;                // Transpose
  float alpha = 1.0f;                   // MatMul
  bool approximate = false;             // Gelu: use the tanh formula, like GPT-2
  int axis = 0, begin = 0, length = 0;  // Slice
  // Filled in by quantization (chapter 5): real multiplier = mult * 2^-shift.
  // Conv2D/Gemm/MatMul: one entry per output channel. AvgPool: one. Add: one per input.
  std::vector<int32_t> mult;
  std::vector<int32_t> shift;
};

struct Value {
  std::string name;
  DType dtype = DType::F32;
  Shape shape;
  bool is_const = false;
  Tensor data;         // only valid when is_const
  float scale = 0.0f;  // quantization scale (real = scale * int8); 0 means "not quantized"
  // Chapter 19: a view has no memory of its own, it is a window into another value.
  int view_of = -1;         // the value that owns the memory, -1: this one does
  int64_t view_offset = 0;  // bytes from the start of the owner
  int view_stride = 0;      // bytes from one row to the next, 0: rows are contiguous
};

struct Node {
  OpKind op = OpKind::Identity;
  std::string name;
  std::vector<int> inputs;  // value ids
  int output = -1;          // value id
  Attrs attrs;
};

struct Graph {
  std::string name;
  std::vector<Value> values;
  std::vector<Node> nodes;   // invariant: always in topological order
  std::vector<int> inputs;   // value ids
  std::vector<int> outputs;  // value ids

  // ---- building ----
  int add_value(const std::string& name, DType dtype, const Shape& shape);
  int add_input(const std::string& name, const Shape& shape);
  int add_constant(const std::string& name, const Tensor& data);
  // Appends a node, infers the shape of its result, and returns the result's value id.
  int add_node(OpKind op, const std::string& name, const std::vector<int>& inputs,
               const Attrs& attrs = Attrs());

  // ---- queries (simple linear scans: small graphs, no cached state to get stale) ----
  int producer_of(int value) const;              // index into nodes, or -1
  std::vector<int> users_of(int value) const;    // indices into nodes
  bool is_output(int value) const;
  // True if exactly one node reads the value (once) and it is not a graph output.
  bool has_single_use(int value) const;

  // ---- editing ----
  void replace_all_uses(int old_value, int new_value);
};

// Computes the result shape of an op, and validates its input shapes.
Shape infer_shape(const Graph& g, OpKind op, const std::vector<int>& inputs, const Attrs& attrs);

// Checks the graph invariants. Throws with a readable message when one is broken.
void verify(const Graph& g);

// Human-readable dump, one line per node.
std::string to_string(const Graph& g);

}  // namespace tnpu
