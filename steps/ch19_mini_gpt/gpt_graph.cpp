#include "ch19_mini_gpt/gpt_graph.h"

#include <algorithm>
#include <cmath>

namespace tnpu {

// Rows [begin, begin + count) of a weight matrix or a bias.
static Tensor rows_of(const Tensor& t, int begin, int count) {
  Shape shape = t.shape;
  shape[0] = count;
  Tensor out = make_tensor(DType::F32, shape);
  int64_t row = t.size() / t.shape[0];
  std::copy_n(t.f32.begin() + begin * row, count * row, out.f32.begin());
  return out;
}

Graph build_gpt_graph(const GptWeights& w, int tokens) {
  check(tokens >= 1 && tokens <= w.context, "build_gpt_graph: the model has only " + std::to_string(w.context) + " positions");
  Graph g;
  g.name = "gpt";
  int d = w.width, depth = d / w.heads;

  auto linear = [&](const std::string& name, int x, const Tensor& weight, const Tensor& bias) {
    return g.add_node(OpKind::MatMul, name, {x, g.add_constant(name + ".w", weight), g.add_constant(name + ".b", bias)});
  };
  auto norm = [&](const std::string& name, int x, const Tensor& gain, const Tensor& shift) {
    Attrs a;
    a.eps = w.eps;
    return g.add_node(OpKind::LayerNorm, name, {x, g.add_constant(name + ".gain", gain), g.add_constant(name + ".shift", shift)}, a);
  };
  auto features = [&](const std::string& name, int x, int begin, int length) {
    Attrs a;
    a.axis = 2;
    a.begin = begin;
    a.length = length;
    return g.add_node(OpKind::Slice, name, {x}, a);
  };

  int x = g.add_input("x", {1, tokens, d});
  for (size_t i = 0; i < w.layers.size(); i++) {
    const GptLayer& l = w.layers[i];
    std::string p = "h" + std::to_string(i) + ".";

    // Attention: every token looks back at the others.
    int n1 = norm(p + "norm1", x, l.norm1_gain, l.norm1_shift);
    int q = linear(p + "q", n1, rows_of(l.qkv, 0, d), rows_of(l.qkv_bias, 0, d));
    int k = linear(p + "k", n1, rows_of(l.qkv, d, d), rows_of(l.qkv_bias, d, d));
    int v = linear(p + "v", n1, rows_of(l.qkv, 2 * d, d), rows_of(l.qkv_bias, 2 * d, d));
    std::vector<int> results;
    for (int h = 0; h < w.heads; h++) {
      std::string head = p + "head" + std::to_string(h) + ".";
      Attrs scale, swap;
      scale.alpha = 1.0f / std::sqrt(static_cast<float>(depth));
      swap.perm = {0, 2, 1};
      int qh = features(head + "q", q, h * depth, depth);
      int kh = features(head + "k", k, h * depth, depth);
      int vh = features(head + "v", v, h * depth, depth);
      int score = g.add_node(OpKind::MatMul, head + "score", {qh, kh}, scale);
      int share = g.add_node(OpKind::CausalSoftmax, head + "softmax", {score});
      int vt = g.add_node(OpKind::Transpose, head + "vt", {vh}, swap);  // MatMul computes a * b^T
      results.push_back(g.add_node(OpKind::MatMul, head + "mix", {share, vt}));
    }
    int all = g.add_node(OpKind::Concat, p + "concat", results);
    x = g.add_node(OpKind::Add, p + "add1", {x, linear(p + "proj", all, l.proj, l.proj_bias)});

    // Feed-forward network: every token thinks for itself.
    int n2 = norm(p + "norm2", x, l.norm2_gain, l.norm2_shift);
    Attrs gelu;
    gelu.approximate = w.approximate_gelu;
    int wide = g.add_node(OpKind::Gelu, p + "gelu", {linear(p + "up", n2, l.up, l.up_bias)}, gelu);
    x = g.add_node(OpKind::Add, p + "add2", {x, linear(p + "down", wide, l.down, l.down_bias)});
  }
  int n = norm("norm", x, w.norm_gain, w.norm_shift);
  g.outputs.push_back(g.add_node(OpKind::MatMul, "head", {n, g.add_constant("head.w", w.tokens)}));
  verify(g);
  return g;
}

}  // namespace tnpu
