// dataset.h - Reads images, labels and raw tensors from disk.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ch01_graph/tensor.h"

namespace tnpu {

std::vector<uint8_t> read_binary_file(const std::string& path);

// MNIST "idx" files. Images are returned as f32 [1, 1, 28, 28] in the range [0, 1].
// limit < 0 loads everything.
std::vector<Tensor> load_idx_images(const std::string& path, int limit = -1);
std::vector<int> load_idx_labels(const std::string& path, int limit = -1);

// Raw little-endian f32 file with a known shape.
Tensor load_raw_f32(const std::string& path, const Shape& shape);

}  // namespace tnpu
