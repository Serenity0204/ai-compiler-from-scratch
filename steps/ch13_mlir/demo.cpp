// Chapter 13 demo: print a tiny graph as MLIR.
#include <cstdio>

#include "ch13_mlir/mlir_export.h"
#include "ch04_passes/passes.h"

using namespace tnpu;

int main() {
  Graph g;
  g.name = "tiny";
  int x = g.add_input("x", {1, 3});
  int w = g.add_constant("w", make_f32({2, 3}, {1, 2, 3, 4, 5, 6}));
  int b = g.add_constant("b", make_f32({2}, {0.5f, -0.5f}));
  int fc = g.add_node(OpKind::Gemm, "fc", {x, w, b});
  g.outputs.push_back(g.add_node(OpKind::Relu, "relu", {fc}));
  optimize_graph(g);
  std::printf("%s", to_string(g).c_str());
  std::printf("\n%s", export_mlir(g, /*elide_weights=*/true).c_str());
  return 0;
}
