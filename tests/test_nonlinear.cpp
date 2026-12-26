// Chapter 18: Gelu and LayerNorm, with floats and with integers.
#include <cmath>
#include <random>

#include "mini_test.h"
#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"
#include "ch05_quantize/quantize.h"
#include "ch12_runtime/runtime.h"
#include "ch14_compiler/compiler.h"
#include "ch15_transformer/tiny_gpt.h"
#include "common/demo_util.h"

using namespace tnpu;

// A graph with a single node: y = op(x).
static Graph one_node(OpKind op, const Shape& shape, const std::vector<Tensor>& constants, bool approximate = false) {
  Graph g;
  std::vector<int> in = {g.add_input("x", shape)};
  for (const Tensor& t : constants) in.push_back(g.add_constant("c" + std::to_string(in.size()), t));
  Attrs a;
  a.approximate = approximate;
  g.outputs.push_back(g.add_node(op, "y", in, a));
  return g;
}

static void test_float_kernels() {
  Tensor x = make_f32({1, 2, 4}, {-2, -1, 0.5f, 2, 2, 2, 6, 6});
  Tensor y = run_graph(one_node(OpKind::Gelu, x.shape, {}), {x});
  for (int i = 0; i < 8; i++) expect(std::fabs(y.f32[i] - gelu(x.f32[i])) < 1e-6, "same Gelu as chapter 15");
  Tensor z = run_graph(one_node(OpKind::Gelu, x.shape, {}, true), {x});
  for (int i = 0; i < 8; i++) expect(std::fabs(y.f32[i] - z.f32[i]) < 1e-3, "the approximation is close");
  expect(z.f32 != y.f32, "but not the same");

  Tensor gain = make_f32({4}, {1, 2, -1, 0.5f}), shift = make_f32({4}, {0, 1, 0, -1});
  Tensor n = run_graph(one_node(OpKind::LayerNorm, x.shape, {gain, shift}), {x});
  for (int t = 0; t < 2; t++) {
    Vector row(x.f32.begin() + t * 4, x.f32.begin() + t * 4 + 4);
    Vector e = layer_norm(row, gain.f32, shift.f32);
    for (int i = 0; i < 4; i++) expect(std::fabs(n.f32[t * 4 + i] - e[i]) < 1e-5, "same LayerNorm as chapter 15");
  }
  expect_error([&] { one_node(OpKind::LayerNorm, {1, 2, 3}, {gain, shift}); }, "[features]");
}

static void test_integer_layer_norm() {
  std::mt19937 rng(1);
  auto uniform = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); };
  for (int round = 0; round < 2000; round++) {
    int n = 1 + static_cast<int>(rng() % 200);
    if (round % 50 == 0) n = 4096;
    int spread = 1 + static_cast<int>(rng() % 128);
    bool per_channel = round % 2 == 1;
    std::vector<int8_t> x(n), y(n);
    Vector real(n), gain(n), shift(n), scale_in(per_channel ? n : 1);
    float base = std::pow(10.0f, uniform(-3, 1));
    for (float& s : scale_in) s = base * (per_channel ? std::pow(10.0f, uniform(-1, 1)) : 1.0f);
    for (int i = 0; i < n; i++) {
      x[i] = static_cast<int8_t>(static_cast<int>(rng() % (2 * spread)) - spread);
      real[i] = x[i] * scale_in[per_channel ? i : 0];
      gain[i] = uniform(-2, 2);
      shift[i] = uniform(-1, 1);
    }
    Vector exact = layer_norm(real, gain, shift);
    float biggest = 1e-3f;
    for (float v : exact) biggest = std::max(biggest, std::fabs(v));
    float out = biggest / 127;
    std::vector<int32_t> table = make_layer_norm_table(gain, shift, 1e-5f, scale_in, {out});
    layer_norm_row_i8(x.data(), n, table.data(), y.data());
    // Per channel, the integer weights are rounded as well.
    double allowed = per_channel ? 1.5 : 0.52;
    for (int i = 0; i < n; i++) {
      double error = std::fabs(y[i] - exact[i] / out);
      expect(error <= allowed, "round " + std::to_string(round) + ", " + std::to_string(n) + " numbers: off by " + std::to_string(error));
    }
  }
  // All numbers equal: the variance is 0, and the result is the shift.
  std::vector<int8_t> same(16, -128), y(16);
  Vector one(16, 1.0f), shift(16, 0.5f);
  layer_norm_row_i8(same.data(), 16, make_layer_norm_table(one, shift, 1e-5f, {0.1f}, {0.01f}).data(), y.data());
  expect(y == std::vector<int8_t>(16, 50), "a constant row gives the shift");
}

static void test_feed_forward_compiles() {
  std::mt19937 rng(3);
  auto random = [&](const Shape& s, float a) {
    Tensor t = make_tensor(DType::F32, s);
    for (float& v : t.f32) v = std::uniform_real_distribution<float>(-a, a)(rng);
    return t;
  };
  for (int round = 0; round < 24; round++) {
    int tokens = 1 + static_cast<int>(rng() % 40), width = 1 + static_cast<int>(rng() % 60);
    Graph g;
    g.name = "ffn";
    int x = g.add_input("x", {1, tokens, width});
    int n = g.add_node(OpKind::LayerNorm, "norm", {x, g.add_constant("gain", random({width}, 2)), g.add_constant("shift", random({width}, 1))});
    int u = g.add_node(OpKind::MatMul, "up", {n, g.add_constant("w1", random({4 * width, width}, 1)), g.add_constant("b1", random({4 * width}, 1))});
    int h = g.add_node(OpKind::Gelu, "gelu", {u});
    int d = g.add_node(OpKind::MatMul, "down", {h, g.add_constant("w2", random({width, 4 * width}, 1))});
    g.outputs.push_back(g.add_node(OpKind::Add, "add", {x, d}));
    std::vector<Tensor> samples = {random({1, tokens, width}, 2), random({1, tokens, width}, 2)};
    Graph q = quantize_graph(g, calibrate(g, samples));
    for (int k = 0; k < 4; k++) {
      CompileOptions o;
      o.fuse = k != 1;
      o.double_buffer = k != 2;
      if (k == 3) o.hw.spm_bytes = 8 * 1024;
      CompileResult r = compile_int8_graph(q, o);
      if (o.fuse) expect(group_name(q, r.groups[1]) == "up+gelu", "Gelu is fused with the layer before it");
      save_program(r.program, temp_path("test_nonlinear.tnpu"));
      Session s(load_program(temp_path("test_nonlinear.tnpu")));
      for (const Tensor& sample : samples) {
        Tensor out = s.run(sample);
        expect(max_abs_diff(out, run_graph(q, {sample})) == 0, "bit-exact");
        if (k == 0) expect(max_abs_diff(out, run_graph(g, {sample})) < 0.1 * calibrate(g, samples)[g.outputs[0]], "close to float");
      }
    }
  }
}

int main() {
  return run_tests({{"float kernels agree with chapter 15", test_float_kernels},
                    {"integer LayerNorm is accurate", test_integer_layer_norm},
                    {"random feed-forward networks are bit-exact", test_feed_forward_compiles}});
}
