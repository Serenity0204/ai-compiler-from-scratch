// Chapters 16 to 18: matrix products of two activations, integer softmax, and whole attention layers.
#include <cmath>
#include <cstdio>

#include "mini_test.h"
#include "random_graph.h"
#include "ch03_interpreter/host_kernels.h"
#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"
#include "ch12_runtime/runtime.h"
#include "ch16_attention/lookup.h"
#include "common/demo_util.h"

using namespace tnpu;

static void test_matmul() {
  Graph g;
  int a = g.add_input("a", {1, 2, 3}), b = g.add_input("b", {1, 2, 3});
  Attrs half;
  half.alpha = 0.5f;
  g.outputs.push_back(g.add_node(OpKind::MatMul, "y", {a, b}, half));
  Tensor y = run_graph(g, {make_f32({1, 2, 3}, {1, 2, 3, 4, 5, 6}), make_f32({1, 2, 3}, {1, 0, 1, 0, 1, 0})});
  expect(y.shape == Shape{1, 2, 2} && y.f32 == std::vector<float>{2, 1, 5, 2.5f}, "alpha * a * b^T");
  int c = g.add_input("c", {1, 2, 4});
  expect_error([&] { g.add_node(OpKind::MatMul, "bad", {a, c}); }, "last dimension differs");
  // More columns than rows is fine since chapter 20 (new tokens x all tokens). The opposite is not.
  int tall = g.add_input("tall", {1, 3, 2});
  expect_error([&] { g.add_node(OpKind::CausalSoftmax, "bad", {tall}); }, "rows <= columns");
}

static void test_integer_softmax() {
  std::mt19937 rng(0);
  for (int round = 0; round < 500; round++) {
    float scale = 0.002f * static_cast<float>(1 + rng() % 100);
    int n = 1 + static_cast<int>(rng() % 60), valid = 1 + static_cast<int>(rng() % n);
    std::vector<int8_t> x(n), p(n);
    for (int8_t& v : x) v = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
    softmax_row_i8(x.data(), n, valid, make_exp_table(scale).data(), p.data());
    Tensor real = make_tensor(DType::F32, {1, valid});
    for (int i = 0; i < valid; i++) real.f32[i] = scale * x[i];
    real = softmax(real);
    for (int i = 0; i < n; i++) {
      float expected = i < valid ? real.f32[i] * 127 : 0;
      expect(std::fabs(static_cast<float>(p[i]) - expected) <= 0.51f, "off by at most the rounding");
    }
    std::vector<int8_t> in_place = x;
    softmax_row_i8(in_place.data(), n, valid, make_exp_table(scale).data(), in_place.data());
    expect(in_place == p, "input and output may share memory");
  }
}

static void test_transpose_disappears() {
  Graph g = load_tgraph("models/lookup.tgraph");
  std::mt19937 rng(3);
  Tensor x = random_lookup(rng).input;
  Tensor before = run_graph(g, {x});
  optimize_graph(g);
  for (const Node& n : g.nodes) expect(n.op != OpKind::Transpose, "no Transpose is left");
  expect(max_abs_diff(before, run_graph(g, {x})) < 1e-4, "same result");
}

static void test_same_as_pytorch() {
  Graph g = load_tgraph("models/lookup.tgraph");
  int in = kLookupTokens * kLookupFeatures, out = kLookupTokens * kLookupClasses;
  Tensor x = load_raw_f32("models/lookup.input.bin", {8, in});
  Tensor expected = load_raw_f32("models/lookup.expected.bin", {8, out});
  for (int i = 0; i < 8; i++) {
    Tensor one = make_tensor(DType::F32, {1, kLookupTokens, kLookupFeatures});
    for (int j = 0; j < in; j++) one.f32[j] = x.f32[i * in + j];
    Tensor y = run_graph(g, {one});
    for (int j = 0; j < out; j++) expect(std::fabs(y.f32[j] - expected.f32[i * out + j]) < 1e-4, "differs from PyTorch");
  }
}

static std::vector<CompileOptions> all_options() {
  std::vector<CompileOptions> all;
  for (bool fuse : {false, true})
    for (bool double_buffer : {false, true})
      for (MemStrategy mem : {MemStrategy::Naive, MemStrategy::FirstFit, MemStrategy::GreedyBySize})
        for (SchedMode sched : {SchedMode::Serial, SchedMode::InOrder, SchedMode::List})
          all.push_back(options(fuse, double_buffer, mem, sched));
  return all;
}

static void expect_bit_exact(const Graph& q, const CompileOptions& o, const std::vector<Tensor>& inputs) {
  Session session(compile_int8_graph(q, o).program);
  for (const Tensor& x : inputs) {
    expect(max_abs_diff(session.run(x), run_graph(q, {x})) == 0, q.name + ": result differs from the interpreter");
  }
}

static void test_lookup_model() {
  Graph g = load_tgraph("models/lookup.tgraph");
  optimize_graph(g);
  std::mt19937 rng(5);
  std::vector<Tensor> samples;
  for (int i = 0; i < 16; i++) samples.push_back(random_lookup(rng).input);
  Graph q = quantize_graph(g, calibrate(g, samples));
  for (CompileOptions o : all_options()) {
    expect_bit_exact(q, o, {samples[0], samples[1]});
    o.hw.spm_bytes = 4 * 1024;
    expect_bit_exact(q, o, {samples[2]});
  }
  // The program file keeps everything the new instruction needs.
  CompileResult r = compile_int8_graph(q, CompileOptions());
  save_program(r.program, temp_path("test_attention.tnpu"));
  Session a(r.program), b(load_program(temp_path("test_attention.tnpu")));
  int right = 0, questions = 0;
  for (int i = 0; i < 50; i++) {
    LookupSequence s = random_lookup(rng);
    Tensor out = a.run(s.input);
    expect(max_abs_diff(out, b.run(s.input)) == 0, "same result after a round trip");
    for (int t = 0; t < kLookupTokens; t++) {
      if (s.answers[t] < 0) continue;
      questions++;
      right += lookup_answer(out, t) == s.answers[t];
    }
  }
  expect(right >= questions * 99 / 100, "the int8 model still answers correctly");
}

// Attention layers of random size, with several heads, residual connections and Relu.
class RandomAttention {
 public:
  explicit RandomAttention(int seed) : rng_(seed), helper_(seed) {}

  Graph make() {
    g_.name = "random attention";
    tokens_ = pick(1, 40);
    width_ = pick(1, 48);
    int x = linear(g_.add_input("x", {1, tokens_, pick(1, 30)}), width_, "embed");
    int layers = pick(1, 2);
    for (int i = 0; i < layers; i++) {
      x = attention(x, "layer" + std::to_string(i));
      if (pick(0, 1) == 1) x = g_.add_node(OpKind::Relu, "relu" + std::to_string(i), {x});
    }
    g_.outputs.push_back(linear(x, pick(1, 40), "head"));
    verify(g_);
    return g_;
  }
  Tensor sample() { return helper_.random_tensor(g_.values[g_.inputs[0]].shape, 1); }

 private:
  int pick(int lo, int hi) { return lo + static_cast<int>(rng_() % static_cast<unsigned>(hi - lo + 1)); }

  int linear(int x, int out, const std::string& name, bool may_have_bias = true) {
    int in = g_.values[x].shape[2];
    std::vector<int> inputs = {x, g_.add_constant(name + ".w", helper_.random_tensor({out, in}, 0.5f))};
    if (may_have_bias && pick(0, 1) == 1) {
      inputs.push_back(g_.add_constant(name + ".b", helper_.random_tensor({out}, 0.5f)));
    }
    return g_.add_node(OpKind::MatMul, name, inputs);
  }

  int attention(int x, const std::string& name) {
    int heads = pick(1, 3), depth = pick(1, 40), sum = -1;
    for (int h = 0; h < heads; h++) {
      std::string head = name + ".h" + std::to_string(h);
      int q = linear(x, depth, head + ".q"), k = pick(0, 4) == 0 ? q : linear(x, depth, head + ".k");
      Attrs scale, swap;
      scale.alpha = 1.0f / std::sqrt(static_cast<float>(depth));
      swap.perm = {0, 2, 1};
      int p = g_.add_node(OpKind::CausalSoftmax, head + ".p", {g_.add_node(OpKind::MatMul, head + ".s", {q, k}, scale)});
      int v = g_.add_node(OpKind::Transpose, head + ".vt", {linear(x, depth, head + ".v", false)}, swap);
      int out = linear(g_.add_node(OpKind::MatMul, head + ".a", {p, v}), width_, head + ".proj");
      // Several heads: the sum of the projections equals the projection of the concatenation.
      sum = sum < 0 ? out : g_.add_node(OpKind::Add, head + ".sum", {sum, out});
    }
    return pick(0, 1) == 1 ? g_.add_node(OpKind::Add, name + ".res", {x, sum}) : sum;
  }

  std::mt19937 rng_;
  RandomGraph helper_;
  Graph g_;
  int tokens_ = 1, width_ = 1;
};

static void test_random_attention() {
  int compiled = 0, tried = 0;
  std::vector<CompileOptions> all = all_options();
  for (int seed = 0; seed < 100; seed++) {
    RandomAttention r(seed);
    Graph g = r.make();
    std::vector<Tensor> samples = {r.sample(), r.sample()};
    optimize_graph(g);
    Graph q = quantize_graph(g, calibrate(g, samples));
    for (int k = 0; k < 4; k++) {
      CompileOptions o = all[(seed * 7 + k * 9) % all.size()];
      o.hw.spm_bytes = (k % 2 == 0 ? 32 : 3) * 1024;
      tried++;
      try {
        expect_bit_exact(q, o, samples);
        compiled++;
      } catch (const std::exception& e) {
        if (std::string(e.what()).find("does not fit") == std::string::npos) throw;
      }
    }
  }
  std::printf("       %d of %d compilations fit into the scratchpad\n", compiled, tried);
  expect(compiled > tried * 3 / 4, "most random models must compile");
}

int main() {
  return run_tests({{"matrix product", test_matmul},
                    {"integer softmax", test_integer_softmax},
                    {"the Transpose of V disappears", test_transpose_disappears},
                    {"same answers as PyTorch", test_same_as_pytorch},
                    {"lookup model: bit-exact and correct", test_lookup_model},
                    {"random attention layers are bit-exact", test_random_attention}});
}
