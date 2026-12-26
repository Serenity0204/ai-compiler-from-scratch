#include "ch23_llm_performance/model_shape.h"

#include "ch04_passes/passes.h"
#include "ch05_quantize/quantize.h"

namespace tnpu {

// Any numbers will do, as long as no two weights are identical: constants that are equal
// would be stored only once (chapter 10).
static Tensor nonsense(const Shape& shape, unsigned& state) {
  Tensor t = make_tensor(DType::F32, shape);
  for (float& v : t.f32) {
    state = state * 1664525u + 1013904223u;
    v = static_cast<float>(state >> 24) / 128.0f - 1.0f;
  }
  return t;
}

static GptWeights shape_of(int layers, int heads, int width, int vocab, int context) {
  GptWeights w;
  unsigned state = 1;
  w.layers.resize(static_cast<size_t>(layers));
  w.heads = heads;
  w.width = width;
  w.vocab = vocab;
  w.context = context;
  w.tokens = nonsense({vocab, width}, state);
  w.positions = nonsense({context, width}, state);
  for (GptLayer& l : w.layers) {
    for (Tensor* t : {&l.norm1_gain, &l.norm1_shift, &l.norm2_gain, &l.norm2_shift, &l.proj_bias, &l.down_bias}) {
      *t = nonsense({width}, state);
    }
    l.qkv = nonsense({3 * width, width}, state);
    l.qkv_bias = nonsense({3 * width}, state);
    l.proj = nonsense({width, width}, state);
    l.up = nonsense({4 * width, width}, state);
    l.up_bias = nonsense({4 * width}, state);
    l.down = nonsense({width, 4 * width}, state);
  }
  w.norm_gain = nonsense({width}, state);
  w.norm_shift = nonsense({width}, state);
  return w;
}

GptWeights gpt2_shape() { return shape_of(12, 12, 768, 50257, 1024); }
GptWeights small_shape() { return shape_of(2, 4, 128, 500, 256); }

Graph graph_for_timing(Graph g) {
  optimize_graph(g);
  Ranges ranges;
  for (int id = 0; id < static_cast<int>(g.values.size()); id++) ranges.max_abs[id] = 1.0f;
  for (int id : values_with_feature_scales(g)) {
    ranges.feature_max[id] = std::vector<float>(static_cast<size_t>(g.values[id].shape.back()), 1.0f);
  }
  return quantize_graph(g, ranges);
}

}  // namespace tnpu
