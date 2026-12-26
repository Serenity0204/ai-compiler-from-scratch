// Interpreter kernels of Gelu and LayerNorm, declared in ch03_interpreter/interpreter.h, and the
// table that the integer LayerNorm needs, declared in ch05_quantize/quant_math.h.
#include <algorithm>
#include <cmath>

#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"

namespace tnpu {

static float gelu(float x, bool approximate) {
  if (!approximate) return x * 0.5f * (1.0f + std::erf(x / std::sqrt(2.0f)));
  const float k = 0.7978845608f;  // sqrt(2 / pi)
  return x * 0.5f * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}

static Tensor layer_norm_f32(const Tensor& x, const Tensor& gain, const Tensor& shift, float eps) {
  Tensor out = make_tensor(DType::F32, x.shape);
  int n = x.shape.back();
  for (int64_t row = 0; row < x.size(); row += n) {
    double mean = 0, variance = 0;
    for (int c = 0; c < n; c++) mean += x.f32[row + c];
    mean /= n;
    for (int c = 0; c < n; c++) variance += (x.f32[row + c] - mean) * (x.f32[row + c] - mean);
    double factor = 1.0 / std::sqrt(variance / n + eps);
    for (int c = 0; c < n; c++) {
      out.f32[row + c] = static_cast<float>((x.f32[row + c] - mean) * factor) * gain.f32[c] + shift.f32[c];
    }
  }
  return out;
}

std::vector<int32_t> make_layer_norm_table(const std::vector<float>& gain, const std::vector<float>& shift,
                                           float eps, const std::vector<float>& scale_in,
                                           const std::vector<float>& scale_out) {
  size_t n = gain.size();
  auto at = [](const std::vector<float>& v, size_t c) { return double{v[v.size() == 1 ? 0 : c]}; };
  // Every channel is multiplied by an integer weight first. That makes room for eps, and it
  // brings channels with different scales (chapter 22) to one common unit. The weights are as
  // large as possible without overflowing 64 bits below.
  double largest = *std::max_element(scale_in.begin(), scale_in.end());
  double top_weight = std::floor(double{1 << 30} / (128.0 * static_cast<double>(n)));
  double squares = 0;  // a few very large channels leave more room than n equal ones
  for (size_t c = 0; c < n; c++) squares += std::pow(at(scale_in, c) / largest, 2);
  if (n <= 1024) top_weight = std::max(top_weight, std::floor((1 << 27) / (128.0 * std::sqrt(n * squares))));
  double unit = largest / top_weight;
  double small = static_cast<double>(eps) * static_cast<double>(n * n) / (unit * unit);
  int64_t e = std::max<int64_t>(1, std::llround(std::min(small, std::ldexp(1.0, 60))));
  std::vector<int32_t> table = {static_cast<int32_t>(e & 0x7fffffff), static_cast<int32_t>(e >> 31), 0, 0};

  for (size_t c = 0; c < n; c++) {
    int32_t weight = std::max(1, static_cast<int32_t>(std::lround(at(scale_in, c) / unit)));
    int32_t mult = 0, bits = 1;
    double rounded = at(scale_in, c) / (weight * unit);  // corrects the rounding of the weight
    double real = gain[c] * rounded / at(scale_out, c) * std::ldexp(1.0, kStepBits - kNormBits);
    if (std::fabs(real) > 1e-12) to_fixed_point(std::fabs(real), mult, bits);
    double bias = std::round(shift[c] / at(scale_out, c) * (1 << kStepBits));
    bias = std::min(1e9, std::max(-1e9, bias));
    table.insert(table.end(), {weight, real < 0 ? -mult : mult, bits, static_cast<int32_t>(bias)});
  }
  return table;
}

Tensor eval_nonlinear_node(const Graph&, const Node& n, const std::vector<const Tensor*>& in) {
  const Tensor& x = *in[0];
  if (x.dtype == DType::F32) {
    if (n.op == OpKind::LayerNorm) return layer_norm_f32(x, *in[1], *in[2], n.attrs.eps);
    Tensor out = x;
    for (float& v : out.f32) v = gelu(v, n.attrs.approximate);
    return out;
  }
  Tensor out = make_tensor(DType::I8, x.shape);
  if (n.op == OpKind::Gelu) {
    for (int64_t i = 0; i < x.size(); i++) out.i8[i] = in[1]->i8[int{x.i8[i]} + 128];
  } else {
    int width = x.shape.back();
    for (int64_t row = 0; row < x.size(); row += width) {
      layer_norm_row_i8(&x.i8[row], width, in[1]->i32.data(), &out.i8[row]);
    }
  }
  return out;
}

}  // namespace tnpu
