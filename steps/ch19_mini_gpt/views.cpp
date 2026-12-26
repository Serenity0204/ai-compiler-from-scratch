// Slice and Concat: the interpreter copies data, the compiler only computes addresses.
#include "ch08_memory/views.h"

#include <cstring>

#include "ch03_interpreter/interpreter.h"

namespace tnpu {

// ---------------------------------------------------------------- the interpreter's version

Tensor eval_view_node(const Graph& g, const Node& n, const std::vector<const Tensor*>& in) {
  const Shape& shape = g.values[n.output].shape;
  Tensor out = make_tensor(in[0]->dtype, shape);
  // Copies `count` numbers. A tensor has either f32 or i8 data here.
  auto copy = [&](const Tensor& from, int64_t from_at, int64_t to_at, int64_t count) {
    if (from.dtype == DType::F32) std::memcpy(&out.f32[to_at], &from.f32[from_at], count * sizeof(float));
    else std::memcpy(&out.i8[to_at], &from.i8[from_at], count);
  };
  int64_t rows = shape[1], width = shape[2];
  if (n.op == OpKind::Slice) {
    int64_t in_width = in[0]->shape[2];
    int64_t first_row = n.attrs.axis == 1 ? n.attrs.begin : 0, first_feature = n.attrs.axis == 2 ? n.attrs.begin : 0;
    for (int64_t r = 0; r < rows; r++) {
      copy(*in[0], (first_row + r) * in_width + first_feature, r * width, width);
    }
    return out;
  }
  int64_t at = 0;
  for (const Tensor* part : in) {
    int64_t part_width = part->shape[2];
    for (int64_t r = 0; r < rows; r++) copy(*part, r * part_width, r * width + at, part_width);
    at += part_width;
  }
  return out;
}

// ---------------------------------------------------------------- the compiler's version

int owner_of(const Graph& g, int value) {
  while (g.values[value].view_of >= 0) value = g.values[value].view_of;
  return value;
}

// Bytes from one row to the next.
static int64_t row_stride(const Value& v) { return v.view_stride != 0 ? v.view_stride : v.shape.back(); }

void assign_views(Graph& g) {
  for (Value& v : g.values) {  // forget the result of an earlier call
    v.view_of = -1;
    v.view_offset = v.view_stride = v.view_step = 0;
  }
  place_appends(g);  // chapter 20
  // Backwards: the place of a Concat's result must be known before its inputs are placed in it.
  for (size_t i = g.nodes.size(); i-- > 0;) {
    const Node& n = g.nodes[i];
    if (n.op != OpKind::Concat) continue;
    const Value& out = g.values[n.output];
    int64_t at = out.view_offset;
    for (int in : n.inputs) {
      Value& part = g.values[in];
      int producer = g.producer_of(in);
      bool ok = producer >= 0 && part.view_of < 0 && !part.is_const && g.nodes[producer].op != OpKind::Slice &&
                g.nodes[producer].op != OpKind::Quantize;
      check(ok, "'" + part.name + "' cannot be computed directly into '" + out.name + "': it already has a place");
      part.view_of = out.view_of >= 0 ? out.view_of : n.output;
      part.view_offset = at;
      part.view_stride = static_cast<int>(row_stride(out));
      at += part.shape[2];
    }
  }
  // Forwards: a slice may be cut from another slice, or from an input of a Concat.
  for (const Node& n : g.nodes) {
    if (n.op != OpKind::Slice) continue;
    const Value& whole = g.values[n.inputs[0]];
    Value& part = g.values[n.output];
    int64_t stride = row_stride(whole);
    part.view_of = whole.view_of >= 0 ? whole.view_of : n.inputs[0];
    part.view_offset = whole.view_offset + n.attrs.begin * (n.attrs.axis == 1 ? stride : 1);
    part.view_stride = static_cast<int>(stride);
    part.view_step = whole.view_step;
  }
}

}  // namespace tnpu
