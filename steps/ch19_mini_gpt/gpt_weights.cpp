#include "ch19_mini_gpt/gpt_weights.h"

#include <cstring>
#include <fstream>

namespace tnpu {

GptWeights load_gpt(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  check(f.good(), "cannot open " + path);
  char magic[4] = {0};
  int32_t size[5] = {0}, approximate = 0;
  float eps = 0;
  f.read(magic, 4);
  f.read(reinterpret_cast<char*>(size), sizeof size);
  f.read(reinterpret_cast<char*>(&eps), 4);
  f.read(reinterpret_cast<char*>(&approximate), 4);
  check(f.good() && std::memcmp(magic, "TGPT", 4) == 0, path + " is not a .tgpt file");
  for (int s : size) check(s > 0 && s <= 1000000, path + ": impossible size");
  check(size[2] % size[3] == 0 && size[2] <= 16384 && size[4] <= 1000, path + ": impossible size");

  GptWeights w;
  w.vocab = size[0];
  w.context = size[1];
  w.width = size[2];
  w.heads = size[3];
  w.eps = eps;
  w.approximate_gelu = approximate != 0;
  w.layers.resize(size[4]);

  auto read = [&](Tensor& t, const Shape& shape) {
    t = make_tensor(DType::F32, shape);
    f.read(reinterpret_cast<char*>(t.f32.data()), t.bytes());
    check(f.good(), path + ": file is truncated");
  };
  int d = w.width;
  read(w.tokens, {w.vocab, d});
  read(w.positions, {w.context, d});
  for (GptLayer& l : w.layers) {
    read(l.norm1_gain, {d});
    read(l.norm1_shift, {d});
    read(l.qkv, {3 * d, d});
    read(l.qkv_bias, {3 * d});
    read(l.proj, {d, d});
    read(l.proj_bias, {d});
    read(l.norm2_gain, {d});
    read(l.norm2_shift, {d});
    read(l.up, {4 * d, d});
    read(l.up_bias, {4 * d});
    read(l.down, {d, 4 * d});
    read(l.down_bias, {d});
  }
  read(w.norm_gain, {d});
  read(w.norm_shift, {d});
  check(f.peek() == std::ifstream::traits_type::eof(), path + ": unexpected data at the end");
  return w;
}

Tensor embed_tokens(const GptWeights& w, const std::vector<int>& ids, int first, int rows) {
  int count = static_cast<int>(ids.size());
  check(count <= rows && first >= 0 && first + count <= w.context, "embed_tokens: too many tokens");
  Tensor x = make_tensor(DType::F32, {1, rows, w.width});
  for (int t = 0; t < count; t++) {
    check(ids[t] >= 0 && ids[t] < w.vocab, "embed_tokens: unknown token " + std::to_string(ids[t]));
    const float* token = &w.tokens.f32[int64_t{ids[t]} * w.width];
    const float* position = &w.positions.f32[int64_t{first + t} * w.width];
    for (int i = 0; i < w.width; i++) x.f32[int64_t{t} * w.width + i] = token[i] + position[i];
  }
  return x;
}

}  // namespace tnpu
