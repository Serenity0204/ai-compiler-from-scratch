// random_gpt.h - Small GPTs with random weights, for tests.
#pragma once

#include <random>

#include "ch19_mini_gpt/gpt_weights.h"

namespace tnpu {

inline Tensor random_numbers(std::mt19937& rng, const Shape& shape, float limit) {
  Tensor t = make_tensor(DType::F32, shape);
  for (float& v : t.f32) v = limit * (static_cast<float>(rng()) / 2147483648.0f - 1.0f);
  return t;
}

inline GptWeights random_gpt(std::mt19937& rng, int vocab, int context, int heads, int depth, int layers) {
  GptWeights w;
  int d = heads * depth;
  auto random = [&](const Shape& s, float limit) { return random_numbers(rng, s, limit); };
  w.vocab = vocab;
  w.context = context;
  w.width = d;
  w.heads = heads;
  w.approximate_gelu = rng() % 2 == 0;
  w.tokens = random({vocab, d}, 1);
  w.positions = random({context, d}, 0.5f);
  for (int i = 0; i < layers; i++) {
    GptLayer l;
    l.norm1_gain = random({d}, 1.5f);
    l.norm1_shift = random({d}, 0.5f);
    l.qkv = random({3 * d, d}, 0.5f);
    l.qkv_bias = random({3 * d}, 1);
    l.proj = random({d, d}, 0.3f);
    l.proj_bias = random({d}, 0.5f);
    l.norm2_gain = random({d}, 1.5f);
    l.norm2_shift = random({d}, 0.5f);
    l.up = random({4 * d, d}, 0.5f);
    l.up_bias = random({4 * d}, 0.5f);
    l.down = random({d, 4 * d}, 0.3f);
    l.down_bias = random({d}, 0.5f);
    w.layers.push_back(l);
  }
  w.norm_gain = random({d}, 1);
  w.norm_shift = random({d}, 0.5f);
  return w;
}

inline std::vector<int> random_ids(std::mt19937& rng, const GptWeights& w, int count) {
  std::vector<int> ids;
  for (int i = 0; i < count; i++) ids.push_back(static_cast<int>(rng() % static_cast<unsigned>(w.vocab)));
  return ids;
}

}  // namespace tnpu
