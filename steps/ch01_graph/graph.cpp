#include "ch01_graph/graph.h"

#include <algorithm>
#include <sstream>

namespace tnpu {

// ---------------------------------------------------------------- op names

struct OpNameEntry {
  OpKind op;
  const char* name;
};

static const OpNameEntry kOpNames[] = {
    {OpKind::Conv2D, "Conv2D"},       {OpKind::Gemm, "Gemm"},
    {OpKind::BatchNorm, "BatchNorm"}, {OpKind::Relu, "Relu"},
    {OpKind::MaxPool, "MaxPool"},     {OpKind::AvgPool, "AvgPool"},
    {OpKind::Add, "Add"},             {OpKind::Flatten, "Flatten"},
    {OpKind::Transpose, "Transpose"}, {OpKind::Softmax, "Softmax"},
    {OpKind::Identity, "Identity"},   {OpKind::Quantize, "Quantize"},
    {OpKind::Dequantize, "Dequantize"}, {OpKind::MatMul, "MatMul"},
    {OpKind::CausalSoftmax, "CausalSoftmax"}, {OpKind::Gelu, "Gelu"},
    {OpKind::LayerNorm, "LayerNorm"}, {OpKind::Slice, "Slice"},
    {OpKind::Concat, "Concat"}, {OpKind::Append, "Append"}};

const char* op_name(OpKind op) {
  for (const OpNameEntry& e : kOpNames) {
    if (e.op == op) return e.name;
  }
  return "?";
}

bool op_from_name(const std::string& name, OpKind& out) {
  for (const OpNameEntry& e : kOpNames) {
    if (name == e.name) {
      out = e.op;
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------- building

int Graph::add_value(const std::string& value_name, DType dtype, const Shape& shape) {
  Value v;
  v.name = value_name;
  v.dtype = dtype;
  v.shape = shape;
  values.push_back(v);
  return static_cast<int>(values.size()) - 1;
}

int Graph::add_input(const std::string& value_name, const Shape& shape) {
  int id = add_value(value_name, DType::F32, shape);
  inputs.push_back(id);
  return id;
}

int Graph::add_constant(const std::string& value_name, const Tensor& data) {
  int id = add_value(value_name, data.dtype, data.shape);
  values[id].is_const = true;
  values[id].data = data;
  return id;
}

int Graph::add_node(OpKind op, const std::string& node_name, const std::vector<int>& node_inputs,
                    const Attrs& attrs) {
  Shape shape = infer_shape(*this, op, node_inputs, attrs);
  DType dtype = values[node_inputs[0]].dtype;
  if (op == OpKind::Quantize) dtype = DType::I8;
  if (op == OpKind::Dequantize) dtype = DType::F32;

  Node n;
  n.op = op;
  n.name = node_name;
  n.inputs = node_inputs;
  n.attrs = attrs;
  n.output = add_value(node_name, dtype, shape);
  nodes.push_back(n);
  return n.output;
}

// ---------------------------------------------------------------- queries

int Graph::producer_of(int value) const {
  for (size_t i = 0; i < nodes.size(); i++) {
    if (nodes[i].output == value) return static_cast<int>(i);
  }
  return -1;
}

std::vector<int> Graph::users_of(int value) const {
  std::vector<int> users;
  for (size_t i = 0; i < nodes.size(); i++) {
    const std::vector<int>& in = nodes[i].inputs;
    if (std::find(in.begin(), in.end(), value) != in.end()) users.push_back(static_cast<int>(i));
  }
  return users;
}

bool Graph::is_output(int value) const {
  return std::find(outputs.begin(), outputs.end(), value) != outputs.end();
}

bool Graph::is_cache(int value) const {
  if (std::find(inputs.begin(), inputs.end(), value) == inputs.end()) return false;
  for (const Node& n : nodes) {
    if (n.op == OpKind::Append && n.inputs[0] == value) return true;
  }
  return false;
}

bool Graph::has_single_use(int value) const {
  if (is_output(value)) return false;
  int uses = 0;
  for (const Node& n : nodes) {
    uses += static_cast<int>(std::count(n.inputs.begin(), n.inputs.end(), value));
  }
  return uses == 1;
}

void Graph::replace_all_uses(int old_value, int new_value) {
  for (Node& n : nodes) std::replace(n.inputs.begin(), n.inputs.end(), old_value, new_value);
  std::replace(outputs.begin(), outputs.end(), old_value, new_value);
}

// ---------------------------------------------------------------- shape inference

// [1, rows, cols] or, for constants, [rows, cols].
static bool is_matrix(const Shape& s) { return s.size() == 2 || (s.size() == 3 && s[0] == 1); }

static int window_out(int in, int kernel, int stride, int pad) {
  return (in + 2 * pad - kernel) / stride + 1;
}

Shape infer_shape(const Graph& g, OpKind op, const std::vector<int>& inputs, const Attrs& a) {
  check(!inputs.empty(), std::string(op_name(op)) + ": needs at least one input");
  for (int id : inputs) {
    check(id >= 0 && id < static_cast<int>(g.values.size()),
          std::string(op_name(op)) + ": input value id out of range");
  }
  const Shape& x = g.values[inputs[0]].shape;
  std::string where = std::string(op_name(op)) + " with input " + shape_str(x) + ": ";
  bool nhwc = a.layout == Layout::NHWC;

  switch (op) {
    case OpKind::Conv2D: {
      check(inputs.size() == 3, where + "expects x, weight, bias");
      const Shape& w = g.values[inputs[1]].shape;
      check(x.size() == 4 && w.size() == 4, where + "expects 4-D input and weight");
      int in_c = nhwc ? x[3] : x[1], in_h = nhwc ? x[1] : x[2], in_w = nhwc ? x[2] : x[3];
      int w_c = nhwc ? w[3] : w[1], k_h = nhwc ? w[1] : w[2], k_w = nhwc ? w[2] : w[3];
      check(in_c == w_c, where + "channel mismatch with weight " + shape_str(w));
      check(k_h == k_w, where + "only square kernels are supported");
      check(g.values[inputs[2]].shape == Shape{w[0]}, where + "bias must be [out_channels]");
      check(a.stride >= 1 && a.pad >= 0, where + "bad stride or pad");
      int out_h = window_out(in_h, k_h, a.stride, a.pad);
      int out_w = window_out(in_w, k_w, a.stride, a.pad);
      check(in_h + 2 * a.pad >= k_h && in_w + 2 * a.pad >= k_w, where + "kernel larger than input");
      if (nhwc) return {x[0], out_h, out_w, w[0]};
      return {x[0], w[0], out_h, out_w};
    }
    case OpKind::MaxPool:
    case OpKind::AvgPool: {
      check(x.size() == 4, where + "expects a 4-D input");
      check(a.kernel >= 1 && a.stride >= 1 && a.pad >= 0 && 2 * a.pad <= a.kernel,
            where + "bad kernel, stride or pad");
      int in_h = nhwc ? x[1] : x[2], in_w = nhwc ? x[2] : x[3];
      check(in_h + 2 * a.pad >= a.kernel && in_w + 2 * a.pad >= a.kernel,
            where + "kernel larger than input");
      int out_h = window_out(in_h, a.kernel, a.stride, a.pad);
      int out_w = window_out(in_w, a.kernel, a.stride, a.pad);
      if (nhwc) return {x[0], out_h, out_w, x[3]};
      return {x[0], x[1], out_h, out_w};
    }
    case OpKind::Gemm: {
      check(inputs.size() == 3, where + "expects x, weight, bias");
      const Shape& w = g.values[inputs[1]].shape;
      check(w.size() == 2 && num_elements(x) == w[1], where + "size mismatch with weight " + shape_str(w));
      check(g.values[inputs[2]].shape == Shape{w[0]}, where + "bias must be [out_features]");
      return {1, w[0]};
    }
    case OpKind::BatchNorm: {
      check(inputs.size() == 5, where + "expects x, scale, bias, mean, var");
      check(x.size() == 4, where + "expects a 4-D input");
      int c = nhwc ? x[3] : x[1];
      for (int i = 1; i < 5; i++) {
        check(g.values[inputs[i]].shape == Shape{c}, where + "parameters must be [channels]");
      }
      return x;
    }
    case OpKind::Add:
      check(inputs.size() == 2 && g.values[inputs[1]].shape == x, where + "expects two equal shapes");
      return x;
    case OpKind::Flatten:
      return {x[0], static_cast<int>(num_elements(x) / x[0])};
    case OpKind::Transpose: {
      check(a.perm.size() == x.size(), where + "perm rank mismatch");
      std::vector<int> sorted = a.perm;
      std::sort(sorted.begin(), sorted.end());
      for (size_t i = 0; i < sorted.size(); i++) {
        check(sorted[i] == static_cast<int>(i), where + "perm is not a permutation");
      }
      Shape out;
      for (int p : a.perm) out.push_back(x[p]);
      return out;
    }
    case OpKind::MatMul: {
      check(inputs.size() == 2 || inputs.size() == 3, where + "expects a, b and maybe a bias");
      const Shape& b = g.values[inputs[1]].shape;
      check(is_matrix(x) && is_matrix(b), where + "expects two matrices");
      check(x.back() == b.back(), where + "last dimension differs from " + shape_str(b));
      check(a.alpha > 0, where + "alpha must be positive");
      int rows = x[x.size() - 2], cols = b[b.size() - 2];
      check(inputs.size() == 2 || g.values[inputs[2]].shape == Shape{cols}, where + "bias must be [columns]");
      return {1, rows, cols};
    }
    case OpKind::CausalSoftmax:
      // The int8 version has a second input: the table of exp() values.
      check(inputs.size() == 1 || inputs.size() == 2, where + "expects one input");
      check(x.size() == 3 && x[0] == 1 && x[1] <= x[2], where + "expects [1, rows, columns], with rows <= columns");
      return x;
    case OpKind::Gelu:
      // The int8 version has a second input: the table with all 256 answers.
      check(inputs.size() == 1 || inputs.size() == 2, where + "expects one input");
      return x;
    case OpKind::LayerNorm:
      check(is_matrix(x), where + "expects a matrix");
      if (g.values[inputs[0]].dtype == DType::I8) {  // gain and shift are packed into one table
        check(inputs.size() == 2, where + "expects x and a table");
      } else {
        check(inputs.size() == 3 && g.values[inputs[1]].shape == Shape{x.back()} &&
                  g.values[inputs[2]].shape == Shape{x.back()},
              where + "gain and shift must be [features]");
      }
      return x;
    case OpKind::Slice: {
      check(inputs.size() == 1 && x.size() == 3 && x[0] == 1, where + "expects one sequence");
      check(a.axis == 1 || a.axis == 2, where + "axis must be 1 or 2");
      check(a.begin >= 0 && a.length >= 1 && a.begin + a.length <= x[a.axis], where + "slice out of range");
      Shape out = x;
      out[a.axis] = a.length;
      return out;
    }
    case OpKind::Concat: {
      check(x.size() == 3 && x[0] == 1, where + "expects sequences");
      Shape out = {1, x[1], 0};
      for (int id : inputs) {
        const Shape& s = g.values[id].shape;
        check(s.size() == 3 && s[0] == 1 && s[1] == x[1], where + "different number of tokens: " + shape_str(s));
        out[2] += s[2];
      }
      return out;
    }
    case OpKind::Append: {
      check(inputs.size() == 2 && x.size() == 3 && x[0] == 1, where + "expects a cache and a new part");
      check(a.axis == 1 || a.axis == 2, where + "axis must be 1 or 2");
      Shape part = g.values[inputs[1]].shape;
      check(part.size() == 3 && part[a.axis] <= x[a.axis], where + "the new part is too large: " + shape_str(part));
      part[a.axis] = x[a.axis];
      check(part == x, where + "does not match the new part " + shape_str(g.values[inputs[1]].shape));
      return x;
    }
    case OpKind::Relu:
    case OpKind::Softmax:
    case OpKind::Identity:
    case OpKind::Quantize:
    case OpKind::Dequantize:
      check(inputs.size() == 1, where + "expects one input");
      return x;
  }
  check(false, "infer_shape: unknown op");
  return {};
}

// ---------------------------------------------------------------- verifier

void verify(const Graph& g) {
  // `defined[v]` becomes true once we have passed the definition of value v.
  std::vector<bool> defined(g.values.size(), false);
  for (int id : g.inputs) defined[id] = true;
  for (size_t i = 0; i < g.values.size(); i++) {
    if (g.values[i].is_const) defined[i] = true;
  }
  for (const Node& n : g.nodes) {
    std::string who = std::string("node '") + n.name + "' (" + op_name(n.op) + "): ";
    for (int in : n.inputs) {
      check(in >= 0 && in < static_cast<int>(g.values.size()), who + "input id out of range");
      check(defined[in], who + "uses '" + g.values[in].name + "' before it is defined");
    }
    check(n.output >= 0 && n.output < static_cast<int>(g.values.size()), who + "bad output id");
    check(!defined[n.output], who + "redefines '" + g.values[n.output].name + "' (breaks SSA)");
    check(infer_shape(g, n.op, n.inputs, n.attrs) == g.values[n.output].shape,
          who + "stored output shape is stale");
    defined[n.output] = true;
  }
  check(!g.outputs.empty(), "graph has no outputs");
  for (int id : g.outputs) check(defined[id], "graph output is never defined");
}

// ---------------------------------------------------------------- printer

std::string to_string(const Graph& g) {
  std::ostringstream os;
  os << "graph " << g.name << " {\n";
  for (int id : g.inputs) {
    os << "  input  %" << g.values[id].name << " : " << dtype_name(g.values[id].dtype)
       << shape_str(g.values[id].shape) << "\n";
  }
  for (const Node& n : g.nodes) {
    const Value& out = g.values[n.output];
    os << "  %" << out.name << " = " << op_name(n.op) << "(";
    for (size_t i = 0; i < n.inputs.size(); i++) {
      const Value& in = g.values[n.inputs[i]];
      // '@' marks constants, '%' marks values computed at run time.
      os << (i ? ", " : "") << (in.is_const ? "@" : "%") << in.name;
    }
    os << ")";
    bool windowed = n.op == OpKind::MaxPool || n.op == OpKind::AvgPool;
    if (windowed) os << " kernel=" << n.attrs.kernel;
    if (windowed || n.op == OpKind::Conv2D) {
      os << " stride=" << n.attrs.stride << " pad=" << n.attrs.pad
         << (n.attrs.layout == Layout::NHWC ? " NHWC" : " NCHW");
    }
    if (n.op == OpKind::Transpose) os << " perm=" << shape_str(n.attrs.perm);
    if (n.op == OpKind::Slice) {
      os << (n.attrs.axis == 1 ? " rows " : " features ") << n.attrs.begin << ".."
         << n.attrs.begin + n.attrs.length - 1;
    }
    if (n.op == OpKind::Append) os << (n.attrs.axis == 1 ? " as rows" : " as columns");
    if (n.op == OpKind::MatMul && n.attrs.alpha != 1.0f) os << " alpha=" << n.attrs.alpha;
    os << " : " << dtype_name(out.dtype) << shape_str(out.shape);
    if (!out.channel_scales.empty()) os << " scale per feature";
    else if (out.scale > 0) os << " scale=" << out.scale;
    os << "\n";
  }
  os << "  return";
  for (int id : g.outputs) os << " %" << g.values[id].name;
  os << "\n}\n";
  return os.str();
}

}  // namespace tnpu
