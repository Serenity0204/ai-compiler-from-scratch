// Importer and f32 interpreter (chapters 2 and 3).
#include <cmath>
#include <cstdio>
#include <fstream>

#include "mini_test.h"
#include "random_graph.h"
#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"

using namespace tnpu;

static void test_conv_by_hand() {
  Graph g;
  int x = g.add_input("x", {1, 1, 3, 3});
  int w = g.add_constant("w", make_f32({1, 1, 2, 2}, {1, 0, 0, 1}));
  int b = g.add_constant("b", make_f32({1}, {10}));
  g.outputs.push_back(g.add_node(OpKind::Conv2D, "c", {x, w, b}));
  Tensor y = run_graph(g, {make_f32({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})});
  expect(y.f32 == std::vector<float>{16, 18, 22, 24}, "1+5+10, 2+6+10, 4+8+10, 5+9+10");
}

static void test_pools_by_hand() {
  Graph g;
  int x = g.add_input("x", {1, 1, 2, 2});
  Attrs a;
  a.kernel = 2;
  a.stride = 2;
  g.outputs.push_back(g.add_node(OpKind::MaxPool, "m", {x}, a));
  Tensor in = make_f32({1, 1, 2, 2}, {1, -2, 3, 6});
  expect(run_graph(g, {in}).f32 == std::vector<float>{6}, "max");
  g.nodes[0].op = OpKind::AvgPool;
  expect(run_graph(g, {in}).f32 == std::vector<float>{2}, "average");
}

static void test_matches_pytorch(const std::string& name) {
  Graph g = load_tgraph("models/" + name + ".tgraph");
  Tensor expected = load_raw_f32("models/" + name + ".expected.bin", {8, 10});
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 8);
  for (int i = 0; i < 8; i++) {
    Tensor y = run_graph(g, {images[i]});
    for (int j = 0; j < 10; j++) {
      expect(std::fabs(y.f32[j] - expected.f32[i * 10 + j]) < 1e-5, name + " differs from PyTorch");
    }
  }
}

static void test_save_and_load() {
  RandomGraph r(7);
  Graph g = r.make();
  save_tgraph(g, temp_path("test_roundtrip.tgraph"));
  Graph h = load_tgraph(temp_path("test_roundtrip.tgraph"));
  Tensor x = r.random_tensor(g.values[g.inputs[0]].shape, 1.0f);
  expect(max_abs_diff(run_graph(g, {x}), run_graph(h, {x})) == 0, "same result after a round trip");
}

static void test_import_errors() {
  std::ofstream(temp_path("test_bad.bin"));
  std::ofstream(temp_path("test_bad.tgraph")) << "tgraph 1\nname bad\ninput x 1,4\nnode Frobnicate y x\noutput y\n";
  expect_error([] { load_tgraph(temp_path("test_bad.tgraph")); }, "test_bad.tgraph:4: unknown op Frobnicate");
  std::ofstream(temp_path("test_bad.tgraph")) << "tgraph 1\nname bad\nconst w 100 0\n";
  expect_error([] { load_tgraph(temp_path("test_bad.tgraph")); }, "too small");
  expect_error([] { load_tgraph(temp_path("does_not_exist.tgraph")); }, "cannot open");
}

int main() {
  return run_tests({{"convolution by hand", test_conv_by_hand},
                    {"pooling by hand", test_pools_by_hand},
                    {"mlp matches PyTorch", [] { test_matches_pytorch("mlp"); }},
                    {"cnn matches PyTorch", [] { test_matches_pytorch("cnn"); }},
                    {"save and load", test_save_and_load},
                    {"readable import errors", test_import_errors}});
}
