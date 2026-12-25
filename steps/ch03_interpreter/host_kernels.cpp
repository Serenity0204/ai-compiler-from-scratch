#include "ch03_interpreter/host_kernels.h"

#include <algorithm>
#include <cmath>

namespace tnpu {

Tensor quantize_tensor(const Tensor& x, float scale) {
  check(x.dtype == DType::F32 && scale > 0, "quantize_tensor: needs an f32 tensor and a scale > 0");
  Tensor out = make_tensor(DType::I8, x.shape);
  for (int64_t i = 0; i < x.size(); i++) {
    double q = std::floor(x.f32[i] / scale + 0.5);
    q = std::min(127.0, std::max(-128.0, q));  // clamp before casting: huge floats would be UB
    out.i8[i] = static_cast<int8_t>(q);
  }
  return out;
}

Tensor dequantize_tensor(const Tensor& x, float scale) {
  check(x.dtype == DType::I8, "dequantize_tensor: needs an i8 tensor");
  Tensor out = make_tensor(DType::F32, x.shape);
  for (int64_t i = 0; i < x.size(); i++) out.f32[i] = scale * x.i8[i];
  return out;
}

Tensor softmax(const Tensor& x) {
  Tensor out = x;
  int64_t last = x.shape.back();
  for (int64_t row = 0; row < x.size() / last; row++) {
    float* p = out.f32.data() + row * last;
    float biggest = *std::max_element(p, p + last);  // subtract max: avoids overflow in exp
    float sum = 0.0f;
    for (int64_t i = 0; i < last; i++) {
      p[i] = std::exp(p[i] - biggest);
      sum += p[i];
    }
    for (int64_t i = 0; i < last; i++) p[i] /= sum;
  }
  return out;
}

Tensor reshape(const Tensor& x, const Shape& shape) {
  check(num_elements(shape) == x.size(), "reshape: element count changes");
  Tensor out = x;
  out.shape = shape;
  return out;
}

}  // namespace tnpu
