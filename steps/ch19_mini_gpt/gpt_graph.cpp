#include "ch19_mini_gpt/gpt_graph.h"

#include <algorithm>
#include <cmath>

namespace tnpu {

Tensor rows_of(const Tensor& t, int begin, int count) {
  Shape shape = t.shape;
  shape[0] = count;
  Tensor out = make_tensor(DType::F32, shape);
  int64_t row = t.size() / t.shape[0];
  std::copy_n(t.f32.begin() + begin * row, count * row, out.f32.begin());
  return out;
}

int GptBuilder::linear(const std::string& name, int x, const Tensor& weight, const Tensor& bias) {
  return g.add_node(OpKind::MatMul, name, {x, g.add_constant(name + ".w", weight), g.add_constant(name + ".b", bias)});
}

int GptBuilder::norm(const std::string& name, int x, const Tensor& gain, const Tensor& shift) {
  Attrs a;
  a.eps = w.eps;
  int gain_id = g.add_constant(name + ".gain", gain), shift_id = g.add_constant(name + ".shift", shift);
  return g.add_node(OpKind::LayerNorm, name, {x, gain_id, shift_id}, a);
}

int GptBuilder::slice(const std::string& name, int x, int axis, int begin, int length) {
  Attrs a;
  a.axis = axis;
  a.begin = begin;
  a.length = length;
  return g.add_node(OpKind::Slice, name, {x}, a);
}

int GptBuilder::swap(const std::string& name, int x) {
  Attrs a;
  a.perm = {0, 2, 1};
  return g.add_node(OpKind::Transpose, name, {x}, a);
}

int GptBuilder::attention_weights(const std::string& name, int q, int k) {
  Attrs a;
  a.alpha = 1.0f / std::sqrt(static_cast<float>(w.width / w.heads));
  return g.add_node(OpKind::CausalSoftmax, name + "softmax", {g.add_node(OpKind::MatMul, name + "score", {q, k}, a)});
}

int GptBuilder::finish_layer(int i, int x, const std::vector<int>& heads) {
  const GptLayer& l = w.layers[static_cast<size_t>(i)];
  std::string p = "h" + std::to_string(i) + ".";
  int all = g.add_node(OpKind::Concat, p + "concat", heads);
  x = g.add_node(OpKind::Add, p + "add1", {x, linear(p + "proj", all, l.proj, l.proj_bias)});

  // Feed-forward network: every token thinks for itself.
  int n = norm(p + "norm2", x, l.norm2_gain, l.norm2_shift);
  Attrs gelu;
  gelu.approximate = w.approximate_gelu;
  int wide = g.add_node(OpKind::Gelu, p + "gelu", {linear(p + "up", n, l.up, l.up_bias)}, gelu);
  return g.add_node(OpKind::Add, p + "add2", {x, linear(p + "down", wide, l.down, l.down_bias)});
}

int GptBuilder::scores(int x) {
  int n = norm("norm", x, w.norm_gain, w.norm_shift);
  return g.add_node(OpKind::MatMul, "head", {n, g.add_constant("head.w", w.head.shape.empty() ? w.tokens : w.head)});
}

Graph build_gpt_graph(const GptWeights& w, int tokens) {
  check(tokens >= 1 && tokens <= w.context, "build_gpt_graph: the model has only " + std::to_string(w.context) + " positions");
  GptBuilder b("gpt", w);
  int d = w.width, depth = d / w.heads;

  int x = b.g.add_input("x", {1, tokens, d});
  for (int i = 0; i < static_cast<int>(w.layers.size()); i++) {
    const GptLayer& l = w.layers[static_cast<size_t>(i)];
    std::string p = "h" + std::to_string(i) + ".";

    // Attention: every token looks back at the others.
    int n = b.norm(p + "norm1", x, l.norm1_gain, l.norm1_shift);
    int q = b.linear(p + "q", n, rows_of(l.qkv, 0, d), rows_of(l.qkv_bias, 0, d));
    int k = b.linear(p + "k", n, rows_of(l.qkv, d, d), rows_of(l.qkv_bias, d, d));
    int v = b.linear(p + "v", n, rows_of(l.qkv, 2 * d, d), rows_of(l.qkv_bias, 2 * d, d));
    std::vector<int> heads;
    for (int h = 0; h < w.heads; h++) {
      std::string head = p + "head" + std::to_string(h) + ".";
      int qh = b.slice(head + "q", q, 2, h * depth, depth);
      int kh = b.slice(head + "k", k, 2, h * depth, depth);
      int vh = b.slice(head + "v", v, 2, h * depth, depth);
      int share = b.attention_weights(head, qh, kh);
      heads.push_back(b.g.add_node(OpKind::MatMul, head + "mix", {share, b.swap(head + "vt", vh)}));  // a * b^T
    }
    x = b.finish_layer(i, x, heads);
  }
  b.g.outputs.push_back(b.scores(x));
  verify(b.g);
  return b.g;
}

}  // namespace tnpu
