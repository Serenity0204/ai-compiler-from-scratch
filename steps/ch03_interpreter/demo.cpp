// Chapter 3 demo: run a graph directly and compare the answers with PyTorch.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"

using namespace tnpu;

int main() {
  std::printf("== 1. A convolution small enough to check by hand ==\n");
  Graph g;
  int x = g.add_input("x", {1, 1, 3, 3});
  int w = g.add_constant("w", make_f32({1, 1, 2, 2}, {1, 0, 0, 1}));
  int b = g.add_constant("b", make_f32({1}, {10}));
  g.outputs.push_back(g.add_node(OpKind::Conv2D, "conv", {x, w, b}));
  Tensor y = run_graph(g, {make_f32({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9})});
  std::printf("result %s: %.0f %.0f %.0f %.0f\n", shape_str(y.shape).c_str(), y.f32[0], y.f32[1], y.f32[2], y.f32[3]);

  std::printf("\n== 2. The same answers as PyTorch? ==\n");
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 8);
  std::vector<int> labels = load_idx_labels("models/data/test-labels.idx", 8);
  for (std::string name : {"mlp", "cnn"}) {
    Graph model = load_tgraph("models/" + name + ".tgraph");
    Tensor expected = load_raw_f32("models/" + name + ".expected.bin", {8, 10});
    double worst = 0;
    std::printf("%s predictions:", name.c_str());
    for (int i = 0; i < 8; i++) {
      Tensor p = run_graph(model, {images[i]});
      for (int j = 0; j < 10; j++) worst = std::max(worst, std::fabs(double{p.f32[j]} - expected.f32[i * 10 + j]));
      std::printf(" %d", static_cast<int>(std::max_element(p.f32.begin(), p.f32.end()) - p.f32.begin()));
    }
    std::printf("   largest difference to PyTorch: %.1e\n", worst);
  }
  std::printf("labels:         ");
  for (int l : labels) std::printf(" %d", l);
  std::printf("\n");
  return 0;
}
