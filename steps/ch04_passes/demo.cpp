// Chapter 4 demo: graph optimizations, first on a toy graph, then on the CNN.
#include <cstdio>
#include <string>

#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"
#include "ch04_passes/passes.h"

using namespace tnpu;

int main() {
  std::printf("== 1. A deliberately clumsy graph ==\n");
  Graph g;
  g.name = "clumsy";
  int x = g.add_input("x", {1, 4});
  int c1 = g.add_constant("c1", make_f32({1, 4}, {1, 2, 3, 4}));
  int c2 = g.add_constant("c2", make_f32({1, 4}, {10, 20, 30, 40}));
  int drop = g.add_node(OpKind::Identity, "dropout", {x});
  int sum = g.add_node(OpKind::Add, "c_sum", {c1, c2});
  int a = g.add_node(OpKind::Relu, "a", {drop});
  int b = g.add_node(OpKind::Relu, "b", {x});
  g.add_node(OpKind::Softmax, "forgotten", {a});
  int ab = g.add_node(OpKind::Add, "ab", {a, b});
  g.outputs.push_back(g.add_node(OpKind::Add, "y", {ab, sum}));
  std::printf("%s", to_string(g).c_str());

  struct Step { const char* name; bool (*run)(Graph&); };
  for (Step s : {Step{"eliminate_identity", eliminate_identity}, Step{"constant_fold", constant_fold},
                 Step{"common_subexpression", common_subexpression}, Step{"dead_code", dead_code}}) {
    s.run(g);
    std::printf("\n-- after %s\n%s", s.name, to_string(g).c_str());
  }

  std::printf("\n== 2. The real CNN ==\n");
  Graph cnn = load_tgraph("models/cnn.tgraph");
  Graph optimized = cnn;
  for (const std::string& line : optimize_graph(optimized)) std::printf("  %s\n", line.c_str());
  std::printf("%s", to_string(optimized).c_str());

  Tensor image = load_idx_images("models/data/test-images.idx", 1)[0];
  std::printf("largest change of the output: %.1e\n",
              max_abs_diff(run_graph(cnn, {image}), run_graph(optimized, {image})));
  return 0;
}
