// host_kernels.h - Work done on the host CPU right before and after the accelerator runs.
// Shared by the interpreter and the runtime, so that both give identical results.
#pragma once

#include <vector>

#include "ch01_graph/tensor.h"

namespace tnpu {

Tensor quantize_tensor(const Tensor& x, float scale);    // f32 -> i8: round(x / scale), clamped
// Chapter 22: one scale for every feature (the last dimension).
Tensor quantize_tensor(const Tensor& x, const std::vector<float>& scales);
Tensor dequantize_tensor(const Tensor& x, float scale);  // i8 -> f32: x * scale
Tensor softmax(const Tensor& x);                         // over the last dimension
Tensor reshape(const Tensor& x, const Shape& shape);

}  // namespace tnpu
