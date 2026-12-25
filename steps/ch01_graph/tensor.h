// tensor.h - The most basic data container: a typed, dense, N-dimensional array.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tnpu {

// Throws std::runtime_error(message) when `ok` is false.
// Do not call it inside hot loops: the message string is built every time.
void check(bool ok, const std::string& message);

enum class DType { F32, I8, I32 };

const char* dtype_name(DType t);
int dtype_size(DType t);  // bytes per element

using Shape = std::vector<int>;

int64_t num_elements(const Shape& shape);
std::string shape_str(const Shape& shape);  // "[1, 28, 28, 16]"

// Row-major strides: strides[i] = how many elements to skip when index i grows by 1.
std::vector<int64_t> row_major_strides(const Shape& shape);

// Exactly one of the three vectors is used, selected by `dtype`.
// (A production compiler would use one untyped byte buffer. Three vectors avoid
// pointer casts, which keeps every kernel in this project easy to read.)
struct Tensor {
  DType dtype = DType::F32;
  Shape shape;
  std::vector<float> f32;
  std::vector<int8_t> i8;
  std::vector<int32_t> i32;

  int64_t size() const { return num_elements(shape); }
  int64_t bytes() const { return size() * dtype_size(dtype); }
};

Tensor make_tensor(DType dtype, const Shape& shape);  // zero-filled
Tensor make_f32(const Shape& shape, const std::vector<float>& data);

// Reorders dimensions: out.shape[i] = in.shape[perm[i]].
Tensor transpose(const Tensor& in, const std::vector<int>& perm);

// Largest |a - b| over all elements. Shapes and dtypes must match.
double max_abs_diff(const Tensor& a, const Tensor& b);

}  // namespace tnpu
