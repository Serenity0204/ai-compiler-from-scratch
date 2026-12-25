// Chapter 1 demo: build a small computation graph by hand, print it, query it, break it.
#include <cstdio>
#include <exception>
#include <string>

#include "ch01_graph/graph.h"

using namespace tnpu;

static void show_strides(const char* label, const Shape& shape) {
  std::vector<int64_t> s = row_major_strides(shape);
  std::printf("%-6s shape %-16s strides [", label, shape_str(shape).c_str());
  for (size_t i = 0; i < s.size(); i++) std::printf("%s%d", i ? ", " : "", static_cast<int>(s[i]));
  std::printf("]\n");
}

int main() {
  // ---------------------------------------------------------------- 1. tensors
  std::printf("== 1. Tensor: shape and strides ==\n");
  show_strides("matrix", {2, 3});
  show_strides("NCHW", {1, 3, 4, 4});
  show_strides("NHWC", {1, 4, 4, 3});

  Tensor m = make_f32({2, 3}, {0, 1, 2, 3, 4, 5});
  std::vector<int64_t> st = row_major_strides(m.shape);
  std::printf("m[1][2] lives at 1*%d + 2*%d = %d, value %.0f\n", static_cast<int>(st[0]),
              static_cast<int>(st[1]), static_cast<int>(1 * st[0] + 2 * st[1]),
              m.f32[1 * st[0] + 2 * st[1]]);

  // ---------------------------------------------------------------- 2. a graph
  std::printf("\n== 2. A residual block as a graph ==\n");
  Graph g;
  g.name = "residual_block";
  int x = g.add_input("x", {1, 8, 16, 16});
  int w = g.add_constant("w", make_tensor(DType::F32, {8, 8, 3, 3}));
  int b = g.add_constant("b", make_tensor(DType::F32, {8}));
  Attrs conv;
  conv.pad = 1;
  int c = g.add_node(OpKind::Conv2D, "conv", {x, w, b}, conv);
  int s = g.add_node(OpKind::Add, "sum", {c, x});
  int y = g.add_node(OpKind::Relu, "y", {s});
  g.outputs.push_back(y);
  verify(g);
  std::printf("%s", to_string(g).c_str());

  // ---------------------------------------------------------------- 3. queries
  std::printf("\n== 3. Asking the graph questions ==\n");
  std::printf("%%sum is produced by: %s\n", op_name(g.nodes[g.producer_of(s)].op));
  std::printf("%%x is used by:");
  for (int user : g.users_of(x)) std::printf(" %s", g.nodes[user].name.c_str());
  std::printf("\n%%conv has a single use: %s\n", g.has_single_use(c) ? "yes" : "no");
  std::printf("%%x has a single use: %s\n", g.has_single_use(x) ? "yes" : "no");

  // ---------------------------------------------------------------- 4. the verifier
  std::printf("\n== 4. The verifier catches mistakes ==\n");
  Graph broken = g;
  std::swap(broken.nodes[0], broken.nodes[1]);  // Add now runs before its operand exists
  try {
    verify(broken);
  } catch (const std::exception& e) {
    std::printf("swapped nodes  -> %s\n", e.what());
  }
  try {
    g.add_node(OpKind::Add, "bad", {x, w});
  } catch (const std::exception& e) {
    std::printf("wrong shapes   -> %s\n", e.what());
  }
  return 0;
}
