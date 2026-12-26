// Interpreter kernels of the two operators that attention needs: MatMul and CausalSoftmax.
// Declared in ch03_interpreter/interpreter.h, which calls them.
#include <algorithm>
#include <cmath>

#include "ch03_interpreter/interpreter.h"
#include "ch03_interpreter/parallel.h"
#include "ch05_quantize/quant_math.h"

namespace tnpu {

// out[t][s] = alpha * sum over d of a[t][d] * b[s][d]  (+ bias[s])
static Tensor matmul_f32(const Tensor& a, const Tensor& b, const Tensor* bias, float alpha,
                         const Shape& out_shape) {
  Tensor out = make_tensor(DType::F32, out_shape);
  int rows = out_shape[1], cols = out_shape[2], depth = a.shape.back();
  parallel_for(cols, int64_t{rows} * cols * depth, [&](int first, int last) {
    for (int s = first; s < last; s++) {
      const float* w = &b.f32[int64_t{s} * depth];
      for (int t = 0; t < rows; t++) {
        float sum = fast_dot(&a.f32[int64_t{t} * depth], w, depth);
        out.f32[int64_t{t} * cols + s] = alpha * sum + (bias != nullptr ? bias->f32[s] : 0.0f);
      }
    }
  });
  return out;
}

static Tensor matmul_i8(const Tensor& a, const Tensor& b, const Tensor* bias, const Attrs& attrs,
                        const Shape& out_shape) {
  Tensor out = make_tensor(DType::I8, out_shape);
  int rows = out_shape[1], cols = out_shape[2], depth = a.shape.back();
  parallel_for(cols, int64_t{rows} * cols * depth, [&](int first, int last) {
    for (int s = first; s < last; s++) {
      const int8_t* w = &b.i8[int64_t{s} * depth];
      for (int t = 0; t < rows; t++) {
        const int8_t* x = &a.i8[int64_t{t} * depth];
        int32_t acc = bias != nullptr ? bias->i32[s] : 0;
        for (int d = 0; d < depth; d++) acc += int32_t{x[d]} * w[d];
        out.i8[int64_t{t} * cols + s] = clamp_i8(requantize(acc, attrs.mult[s], attrs.shift[s]), -128, 127);
      }
    }
  });
  return out;
}

// Row t may only look at the columns 0..t. Everything after it is the future. With a cache
// (chapter 20) the first row is token number `position` of the text, not token 0.
static Tensor causal_softmax_f32(const Tensor& x, int position) {
  Tensor out = make_tensor(DType::F32, x.shape);
  int rows = x.shape[1], cols = x.shape[2];
  check(position + rows <= cols, "CausalSoftmax: the text is too long");
  for (int row = 0; row < rows; row++) {
    const float* in = &x.f32[int64_t{row} * cols];
    float* p = &out.f32[int64_t{row} * cols];
    int t = position + row;
    float biggest = *std::max_element(in, in + t + 1);
    float sum = 0.0f;
    for (int s = 0; s <= t; s++) {
      p[s] = std::exp(in[s] - biggest);
      sum += p[s];
    }
    for (int s = 0; s <= t; s++) p[s] /= sum;
  }
  return out;
}

static Tensor causal_softmax_i8(const Tensor& x, const Tensor& exp_table, int position) {
  Tensor out = make_tensor(DType::I8, x.shape);
  int rows = x.shape[1], cols = x.shape[2];
  check(position + rows <= cols, "CausalSoftmax: the text is too long");
  for (int row = 0; row < rows; row++) {
    int64_t at = int64_t{row} * cols;
    softmax_row_i8(&x.i8[at], cols, position + row + 1, exp_table.i32.data(), &out.i8[at]);
  }
  return out;
}

Tensor eval_attention_node(const Graph& g, const Node& n, const std::vector<const Tensor*>& in) {
  const Shape& out_shape = g.values[n.output].shape;
  bool quantized = in[0]->dtype == DType::I8;
  if (n.op == OpKind::MatMul) {
    const Tensor* bias = in.size() > 2 ? in[2] : nullptr;
    return quantized ? matmul_i8(*in[0], *in[1], bias, n.attrs, out_shape)
                     : matmul_f32(*in[0], *in[1], bias, n.attrs.alpha, out_shape);
  }
  check(n.op == OpKind::CausalSoftmax, std::string("not an attention op: ") + op_name(n.op));
  return quantized ? causal_softmax_i8(*in[0], *in[1], g.position) : causal_softmax_f32(*in[0], g.position);
}

}  // namespace tnpu
