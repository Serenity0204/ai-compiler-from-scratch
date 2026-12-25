#include "ch01_graph/tensor.h"

#include <cmath>
#include <stdexcept>

namespace tnpu {

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

const char* dtype_name(DType t) {
  switch (t) {
    case DType::F32: return "f32";
    case DType::I8: return "i8";
    case DType::I32: return "i32";
  }
  return "?";
}

int dtype_size(DType t) { return t == DType::I8 ? 1 : 4; }

int64_t num_elements(const Shape& shape) {
  int64_t n = 1;
  for (int d : shape) n *= d;
  return n;
}

std::string shape_str(const Shape& shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); i++) {
    if (i > 0) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

std::vector<int64_t> row_major_strides(const Shape& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}

Tensor make_tensor(DType dtype, const Shape& shape) {
  Tensor t;
  t.dtype = dtype;
  t.shape = shape;
  int64_t n = num_elements(shape);
  if (dtype == DType::F32) t.f32.assign(n, 0.0f);
  if (dtype == DType::I8) t.i8.assign(n, 0);
  if (dtype == DType::I32) t.i32.assign(n, 0);
  return t;
}

Tensor make_f32(const Shape& shape, const std::vector<float>& data) {
  check(num_elements(shape) == static_cast<int64_t>(data.size()),
        "make_f32: data size does not match shape " + shape_str(shape));
  Tensor t;
  t.dtype = DType::F32;
  t.shape = shape;
  t.f32 = data;
  return t;
}

Tensor transpose(const Tensor& in, const std::vector<int>& perm) {
  int rank = static_cast<int>(in.shape.size());
  check(static_cast<int>(perm.size()) == rank, "transpose: perm rank mismatch");

  Shape out_shape(rank);
  for (int i = 0; i < rank; i++) out_shape[i] = in.shape[perm[i]];
  Tensor out = make_tensor(in.dtype, out_shape);
  std::vector<int64_t> in_strides = row_major_strides(in.shape);

  // Walk over the output in order, keeping a multi-dimensional counter `idx`.
  std::vector<int> idx(rank, 0);
  for (int64_t o = 0; o < out.size(); o++) {
    int64_t src = 0;
    for (int d = 0; d < rank; d++) src += idx[d] * in_strides[perm[d]];

    if (in.dtype == DType::F32) out.f32[o] = in.f32[src];
    if (in.dtype == DType::I8) out.i8[o] = in.i8[src];
    if (in.dtype == DType::I32) out.i32[o] = in.i32[src];

    // Increment the counter like an odometer: last digit first, then carry.
    for (int d = rank - 1; d >= 0; d--) {
      idx[d]++;
      if (idx[d] < out_shape[d]) break;
      idx[d] = 0;
    }
  }
  return out;
}

double max_abs_diff(const Tensor& a, const Tensor& b) {
  check(a.dtype == b.dtype, "max_abs_diff: dtype mismatch");
  check(a.shape == b.shape, "max_abs_diff: shape mismatch " + shape_str(a.shape) + " vs " +
                                shape_str(b.shape));
  double worst = 0.0;
  for (int64_t i = 0; i < a.size(); i++) {
    double x = 0, y = 0;
    if (a.dtype == DType::F32) { x = a.f32[i]; y = b.f32[i]; }
    if (a.dtype == DType::I8) { x = a.i8[i]; y = b.i8[i]; }
    if (a.dtype == DType::I32) { x = a.i32[i]; y = b.i32[i]; }
    double d = std::fabs(x - y);
    if (d > worst) worst = d;
  }
  return worst;
}

}  // namespace tnpu
