// Chapter 19: complete GPT models: graph passes, views, and bit-exact compilation.
#include <cmath>
#include <cstdio>

#include "mini_test.h"
#include "random_gpt.h"
#include "ch03_interpreter/interpreter.h"
#include "ch08_memory/views.h"
#include "ch12_runtime/runtime.h"
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "common/demo_util.h"

using namespace tnpu;

static int count(const Graph& g, OpKind op) {
  int n = 0;
  for (const Node& node : g.nodes) n += node.op == op;
  return n;
}

static void test_same_as_pytorch() {
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  Characters characters("models/mini_gpt.vocab");
  std::vector<int> ids = characters.encode(read_text_file("models/mini_gpt.valid.txt").substr(0, 64));
  Tensor y = run_graph(build_gpt_graph(w, w.context), {embed_tokens(w, ids, 0, w.context)});
  Tensor expected = load_raw_f32("models/mini_gpt.expected.bin", {1, w.context, w.vocab});
  expect(max_abs_diff(y, expected) < 1e-3, "differs from PyTorch");
}

static void test_optimized_graph() {
  std::mt19937 rng(1);
  GptWeights w = random_gpt(rng, 20, 12, 3, 4, 2);
  Graph g = build_gpt_graph(w, 12);
  Tensor x = embed_tokens(w, random_ids(rng, w, 12), 0, 12);
  Tensor before = run_graph(g, {x});
  expect(count(g, OpKind::Transpose) == 6, "one Transpose per head");
  optimize_graph(g);
  expect(count(g, OpKind::Transpose) == 0, "no Transpose is left");
  expect(max_abs_diff(before, run_graph(g, {x})) < 2e-4, "same result");
}

static void test_bias_stays_when_it_must() {
  // Another reader of V: moving the bias would change what it sees.
  std::mt19937 rng(2);
  Graph g;
  int x = g.add_input("x", {1, 4, 3});
  int v = g.add_node(OpKind::MatMul, "v", {x, g.add_constant("w", random_numbers(rng, {3, 3}, 1)), g.add_constant("b", random_numbers(rng, {3}, 1))});
  Attrs swap;
  swap.perm = {0, 2, 1};
  int t = g.add_node(OpKind::Transpose, "t", {v}, swap);
  int p = g.add_node(OpKind::CausalSoftmax, "p", {g.add_node(OpKind::MatMul, "s", {x, x})});
  int a = g.add_node(OpKind::MatMul, "a", {p, t});
  g.outputs.push_back(g.add_node(OpKind::Add, "y", {a, v}));
  Tensor in = random_numbers(rng, {1, 4, 3}, 1), before = run_graph(g, {in});
  expect(!move_value_bias(g), "the rule must not fire");
  optimize_graph(g);
  expect(max_abs_diff(before, run_graph(g, {in})) < 1e-5, "same result");
}

static void test_views() {
  Graph g;
  int x = g.add_input("x", {1, 4, 6});
  auto slice = [&](int from, int axis, int begin, int length) {
    Attrs a;
    a.axis = axis;
    a.begin = begin;
    a.length = length;
    return g.add_node(OpKind::Slice, "s", {from}, a);
  };
  int right = slice(x, 2, 4, 2), corner = slice(right, 1, 3, 1);
  int a = g.add_node(OpKind::Relu, "a", {right}), b = g.add_node(OpKind::Relu, "b", {slice(x, 2, 0, 3)});
  int c = g.add_node(OpKind::Concat, "c", {a, b});
  g.outputs.push_back(c);
  Tensor in = make_tensor(DType::F32, {1, 4, 6});
  for (int i = 0; i < 24; i++) in.f32[i] = static_cast<float>(i);
  std::map<int, Tensor> all = run_graph_all(g, {in});
  expect(all.at(corner).f32 == std::vector<float>{22, 23}, "slice of a slice");
  expect(all.at(c).f32[5] == 10 && all.at(c).f32[7] == 6, "side by side");

  assign_views(g);
  expect(owner_of(g, corner) == x && g.values[corner].view_offset == 22, "address of a slice of a slice");
  expect(owner_of(g, b) == c && g.values[b].view_offset == 2 && g.values[b].view_stride == 5, "inputs live in the result");
  Graph twice = g;
  twice.outputs.push_back(twice.add_node(OpKind::Concat, "d", {b, b}));
  expect_error([&] { assign_views(twice); }, "already has a place");
  expect_error([&] { slice(x, 2, 5, 2); }, "out of range");
}

static void expect_bit_exact(const Graph& q, const CompileOptions& o, const std::vector<Tensor>& inputs) {
  Session session(compile_int8_graph(q, o).program);
  for (const Tensor& x : inputs) {
    expect(max_abs_diff(session.run(x), run_graph(q, {x})) == 0, "result differs from the interpreter");
  }
}

static void test_random_gpts() {
  for (int seed = 0; seed < 24; seed++) {
    std::mt19937 rng(seed);
    auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
    int tokens = pick(1, 20);
    GptWeights w = random_gpt(rng, pick(2, 30), tokens, pick(1, 4), pick(1, 12), pick(1, 2));
    Graph g = build_gpt_graph(w, tokens);
    optimize_graph(g);
    std::vector<Tensor> samples;
    for (int i = 0; i < 2; i++) samples.push_back(embed_tokens(w, random_ids(rng, w, tokens), 0, tokens));
    Graph q = quantize_graph(g, calibrate(g, samples));
    for (int k = 0; k < 4; k++) {
      CompileOptions o;
      o.fuse = pick(0, 1) == 1;
      o.double_buffer = pick(0, 1) == 1;
      o.memory = static_cast<MemStrategy>(pick(0, 2));
      o.sched = static_cast<SchedMode>(pick(0, 2));
      if (k % 2 == 1) o.hw.spm_bytes = 6 * 1024;
      expect_bit_exact(q, o, samples);
    }
  }
}

int main() {
  return run_tests({{"same scores as PyTorch", test_same_as_pytorch},
                    {"no Transpose is left, same result", test_optimized_graph},
                    {"the bias stays when V has other readers", test_bias_stays_when_it_must},
                    {"slices and concatenations", test_views},
                    {"random GPTs are bit-exact", test_random_gpts}});
}
