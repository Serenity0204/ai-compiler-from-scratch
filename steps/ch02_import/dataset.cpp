#include "ch02_import/dataset.h"

#include <cstring>
#include <fstream>
#include <iterator>

namespace tnpu {

std::vector<uint8_t> read_binary_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  check(f.good(), "cannot open file: " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static uint32_t read_be32(const std::vector<uint8_t>& b, size_t at) {
  check(at + 4 <= b.size(), "idx file is truncated");
  return (uint32_t{b[at]} << 24) | (uint32_t{b[at + 1]} << 16) | (uint32_t{b[at + 2]} << 8) | b[at + 3];
}

std::vector<Tensor> load_idx_images(const std::string& path, int limit) {
  std::vector<uint8_t> b = read_binary_file(path);
  check(read_be32(b, 0) == 2051, path + " is not an (uncompressed) idx image file");
  int count = static_cast<int>(read_be32(b, 4));
  int h = static_cast<int>(read_be32(b, 8)), w = static_cast<int>(read_be32(b, 12));
  if (limit >= 0 && limit < count) count = limit;
  check(b.size() >= 16 + static_cast<size_t>(count) * h * w, path + " is truncated");
  std::vector<Tensor> images;
  size_t at = 16;
  for (int i = 0; i < count; i++) {
    Tensor t = make_tensor(DType::F32, {1, 1, h, w});
    for (float& v : t.f32) v = static_cast<float>(b[at++]) / 255.0f;
    images.push_back(t);
  }
  return images;
}

std::vector<int> load_idx_labels(const std::string& path, int limit) {
  std::vector<uint8_t> b = read_binary_file(path);
  check(read_be32(b, 0) == 2049, path + " is not an (uncompressed) idx label file");
  int count = static_cast<int>(read_be32(b, 4));
  if (limit >= 0 && limit < count) count = limit;
  check(b.size() >= 8 + static_cast<size_t>(count), path + " is truncated");
  return std::vector<int>(b.begin() + 8, b.begin() + 8 + count);
}

Tensor load_raw_f32(const std::string& path, const Shape& shape) {
  std::vector<uint8_t> b = read_binary_file(path);
  Tensor t = make_tensor(DType::F32, shape);
  check(static_cast<int64_t>(b.size()) == t.bytes(), path + ": unexpected file size");
  std::memcpy(t.f32.data(), b.data(), b.size());
  return t;
}

}  // namespace tnpu
