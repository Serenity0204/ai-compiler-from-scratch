// Graph optimizations (chapter 4) and quantization (chapter 5).
#include <cmath>

#include "mini_test.h"
#include "random_graph.h"
#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"
#include "ch04_passes/passes.h"
#include "ch05_quantize/quant_math.h"
#include "ch05_quantize/quantize.h"

using namespace tnpu;

static int count_ops(const Graph& g, OpKind op) {
  int n = 0;
  for (const Node& node : g.nodes) n += node.op == op;
  return n;
}

static void test_constant_fold() {
  Graph g;
  int x = g.add_input("x", {2});
  int a = g.add_constant("a", make_f32({2}, {1, 2}));
  int b = g.add_constant("b", make_f32({2}, {3, 4}));
  int ab = g.add_node(OpKind::Add, "ab", {a, b});
  g.outputs.push_back(g.add_node(OpKind::Add, "y", {x, ab}));
  expect(constant_fold(g), "changed");
  expect(g.nodes.size() == 1, "one Add left");
  expect(g.values[ab].data.f32 == std::vector<float>{4, 6}, "folded value");
  expect(!constant_fold(g), "nothing left to do");
}

static void test_cse_and_dce() {
  Graph g;
  int x = g.add_input("x", {4});
  int a = g.add_node(OpKind::Relu, "a", {x});
  int b = g.add_node(OpKind::Relu, "b", {x});
  g.add_node(OpKind::Softmax, "unused", {g.add_node(OpKind::Relu, "also_unused", {a})});
  g.outputs.push_back(g.add_node(OpKind::Add, "y", {a, b}));
  expect(common_subexpression(g), "found the duplicate");
  expect(g.nodes.back().inputs == std::vector<int>{a, a}, "y = a + a");
  expect(dead_code(g), "removed dead nodes");
  expect(g.nodes.size() == 2, "a and y remain");
  verify(g);
}

static void test_cse_respects_attributes() {
  Graph g;
  int x = g.add_input("x", {1, 1, 4, 4});
  Attrs p;
  p.kernel = 2;
  p.stride = 1;
  p.pad = 1;
  int a = g.add_node(OpKind::MaxPool, "a", {x}, p);
  p.kernel = 3;
  p.pad = 1;
  g.outputs = {a, g.add_node(OpKind::MaxPool, "b", {x}, p)};
  expect(!common_subexpression(g), "different kernels are different computations");
}

static void test_batchnorm_with_two_users_is_kept() {
  // If the convolution result is also used elsewhere, its weights must not be changed.
  RandomGraph r(3);
  Graph g;
  int x = g.add_input("x", {1, 2, 4, 4});
  int c = g.add_node(OpKind::Conv2D, "c", {x, g.add_constant("w", r.random_tensor({2, 2, 1, 1}, 1)),
                                           g.add_constant("b", r.random_tensor({2}, 1))});
  Tensor one = make_f32({2}, {1, 1});
  int k = g.add_constant("one", one);
  int bn = g.add_node(OpKind::BatchNorm, "bn", {c, k, k, k, k});
  g.outputs.push_back(g.add_node(OpKind::Add, "y", {bn, c}));
  expect(!fold_conv_batchnorm(g), "folding would be wrong here");
}

static void test_real_models() {
  for (std::string name : {"mlp", "cnn"}) {
    Graph g = load_tgraph("models/" + name + ".tgraph");
    Graph o = g;
    optimize_graph(o);
    expect(count_ops(o, OpKind::BatchNorm) == 0, "no BatchNorm left");
    expect(count_ops(o, OpKind::Identity) == 0, "no Dropout left");
    expect(count_ops(o, OpKind::Transpose) <= 1, "only the input Transpose may remain");
    for (const Tensor& x : load_idx_images("models/data/test-images.idx", 5)) {
      expect(max_abs_diff(run_graph(g, {x}), run_graph(o, {x})) < 1e-5, name + " keeps its meaning");
    }
  }
}

static void test_random_graphs_keep_their_meaning() {
  for (int seed = 0; seed < 150; seed++) {
    RandomGraph r(seed);
    Graph g = r.make();
    Graph o = g;
    optimize_graph(o);
    Tensor x = r.random_tensor(g.values[g.inputs[0]].shape, 1.0f);
    Tensor a = run_graph(g, {x}), b = run_graph(o, {x});
    double size = 1.0;
    for (float v : a.f32) size = std::max(size, static_cast<double>(std::fabs(v)));
    expect(max_abs_diff(a, b) < 1e-4 * size, "seed " + std::to_string(seed));
  }
}

static void test_fixed_point() {
  for (double real : {1e-6, 0.0003, 0.1, 0.5, 0.99999999999, 1.0, 3.7, 100.0}) {
    int32_t m = 0, s = 0;
    to_fixed_point(real, m, s);
    double back = std::ldexp(static_cast<double>(m), -s);
    expect(std::fabs(back - real) <= real * 1e-9, "accurate to 9 digits");
  }
  expect(requantize(1000, 1 << 30, 31) == 500, "1000 * 0.5");
  expect(requantize(3, 1 << 30, 31) == 2, "1.5 rounds up to 2");
  expect(requantize(-3, 1 << 30, 31) == -1, "-1.5 rounds up to -1");
}

static void test_quantized_accuracy() {
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx");
  std::vector<int> labels = load_idx_labels("models/data/test-labels.idx");
  for (std::string name : {"mlp", "cnn"}) {
    Graph g = load_tgraph("models/" + name + ".tgraph");
    optimize_graph(g);
    Graph q = quantize_graph(g, calibrate(g, load_idx_images("models/data/calib-images.idx", 32)));
    int hits = 0;
    for (size_t i = 0; i < images.size(); i++) {
      Tensor y = run_graph(q, {images[i]});
      hits += std::max_element(y.f32.begin(), y.f32.end()) - y.f32.begin() == labels[i];
    }
    expect(hits >= 194, name + ": only " + std::to_string(hits) + " of 200 correct after quantization");
  }
}

int main() {
  return run_tests({{"constant folding", test_constant_fold},
                    {"cse and dce", test_cse_and_dce},
                    {"cse compares attributes", test_cse_respects_attributes},
                    {"no unsafe Conv+BatchNorm folding", test_batchnorm_with_two_users_is_kept},
                    {"real models keep their meaning", test_real_models},
                    {"150 random graphs keep their meaning", test_random_graphs_keep_their_meaning},
                    {"fixed-point multipliers", test_fixed_point},
                    {"quantized models stay accurate", test_quantized_accuracy}});
}
