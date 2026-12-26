// Chapter 20: with a KV cache, the answers must stay exactly the same.
#include <cstdio>

#include "mini_test.h"
#include "random_gpt.h"
#include "ch03_interpreter/host_kernels.h"
#include "ch03_interpreter/interpreter.h"
#include "ch04_passes/passes.h"
#include "ch08_memory/views.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "common/demo_util.h"

using namespace tnpu;

static void test_append() {
  Graph g;
  int x = g.add_input("x", {1, 1, 2}), rows = g.add_input("rows", {1, 3, 2}), columns = g.add_input("columns", {1, 2, 3});
  int y = g.add_node(OpKind::Relu, "y", {x});
  Attrs a, swap;
  a.axis = 1;
  swap.perm = {0, 2, 1};
  g.outputs.push_back(g.add_node(OpKind::Append, "all_rows", {rows, y}, a));
  a.axis = 2;
  g.outputs.push_back(g.add_node(OpKind::Append, "all_columns", {columns, g.add_node(OpKind::Transpose, "t", {y}, swap)}, a));
  Tensor token = make_tensor(DType::F32, {1, 1, 2}), empty = make_tensor(DType::F32, {1, 3, 2});
  token.f32 = {7, 8};
  g.position = 1;
  std::map<int, Tensor> all = run_graph_all(g, {token, empty, reshape(empty, {1, 2, 3})});
  expect(all.at(g.outputs[0]).f32 == std::vector<float>{0, 0, 7, 8, 0, 0}, "row 1");
  expect(all.at(g.outputs[1]).f32 == std::vector<float>{0, 7, 0, 0, 8, 0}, "column 1");
  expect(max_position(g) == 2, "3 places, 1 new token");
  g.position = 3;
  expect_error([&] { run_graph_all(g, {token, empty, reshape(empty, {1, 2, 3})}); }, "cache is full");
}

// Feeds a text piece by piece into the float graphs and compares with the graph without cache.
static void test_float() {
  std::mt19937 rng(3);
  GptWeights w = random_gpt(rng, 20, 12, 2, 6, 2);
  std::vector<int> ids = random_ids(rng, w, 12);
  Tensor expected = run_graph(build_gpt_graph(w, 12), {embed_tokens(w, ids, 0, 12)});

  Graph g = build_cached_gpt_graph(w, 3, 12, true);
  optimize_graph(g);
  std::vector<Tensor> inputs(1);
  for (size_t i = 1; i < g.inputs.size(); i++) inputs.push_back(make_tensor(DType::F32, g.values[g.inputs[i]].shape));
  for (int at = 0; at < 12; at += 3) {
    g.position = at;
    inputs[0] = embed_tokens(w, {ids.begin() + at, ids.begin() + at + 3}, at, 3);
    std::map<int, Tensor> all = run_graph_all(g, inputs);
    for (size_t i = 1; i < inputs.size(); i++) inputs[i] = all.at(g.outputs[i]);
    const Tensor& scores = all.at(g.outputs[0]);
    for (int i = 0; i < 3 * w.vocab; i++) {
      expect(std::fabs(scores.f32[i] - expected.f32[at * w.vocab + i]) < 1e-3, "differs from the graph without cache");
    }
  }
}

// The compiled programs against the interpreter running the int8 graph without cache.
static void test_int8() {
  for (int seed = 0; seed < 16; seed++) {
    std::mt19937 rng(seed);
    auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
    int chunk = pick(1, 5), context = chunk * pick(1, 4);
    GptWeights w = random_gpt(rng, pick(2, 30), context, pick(1, 3), pick(1, 12), pick(1, 2));
    std::vector<int> text = random_ids(rng, w, 2 * context);
    CompileOptions o;
    o.fuse = pick(0, 1) == 1;
    o.double_buffer = pick(0, 1) == 1;
    o.memory = static_cast<MemStrategy>(pick(0, 2));
    o.sched = static_cast<SchedMode>(pick(0, 2));
    Graph q = compile_gpt(w, context, text, o).graph;
    CachedPrograms programs = compile_cached_gpt(w, context, chunk, text, o);
    CachedGenerator writer(w, programs);
    for (int round = 0; round < 2; round++) {  // the second text must not see the first one
      std::vector<int> ids = random_ids(rng, w, context);
      Tensor expected = run_graph(q, {embed_tokens(w, ids, 0, context)});
      int prompt = pick(1, context);
      std::vector<float> scores = writer.start({ids.begin(), ids.begin() + prompt});
      for (int t = prompt; ; t++) {
        std::vector<float> row(expected.f32.begin() + (t - 1) * w.vocab, expected.f32.begin() + t * w.vocab);
        expect(scores == row, "differs from the model without cache");
        if (t == context) break;
        scores = writer.next(ids[t]);
      }
      expect_error([&] { writer.next(0); }, "cache is full");
    }
  }
}

static void test_shared_memory() {
  std::mt19937 rng(5);
  GptWeights w = random_gpt(rng, 20, 8, 2, 4, 2);
  std::vector<int> text = random_ids(rng, w, 16);
  CachedPrograms p = compile_cached_gpt(w, 8, 4, text, CompileOptions());
  expect(p.decode.program.constants.empty(), "constants are stored once");
  expect(p.prefill.cache_bytes == 2 * 2 * 8 * 8, "2 layers x (K + V) x 8 tokens x 8 features");
  expect(p.prefill.program.max_position == 4 && p.decode.program.max_position == 7, "room for the new tokens");
  expect_error([&] { Session s({p.decode.program, p.prefill.program}); s.run(1, Tensor(), 5); }, "not compiled together");

  std::string file = temp_path("test_kv_cache.tnpu");
  save_program(p.decode.program, file);
  Program loaded = load_program(file);
  expect(loaded.max_position == 7 && to_string(loaded) == to_string(p.decode.program), "survives a file");
  std::remove(file.c_str());
}

int main() {
  return run_tests({{"Append writes rows and columns", test_append},
                    {"float: same scores with a cache", test_float},
                    {"int8: same bits with a cache", test_int8},
                    {"weights and caches are shared", test_shared_memory}});
}
