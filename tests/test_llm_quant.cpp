// Tests for chapter 22: quantization of models with a few very large features.
#include <cmath>
#include <cstdio>
#include <random>

#include "ch03_interpreter/host_kernels.h"
#include "ch03_interpreter/interpreter.h"
#include "ch04_passes/passes.h"
#include "ch05_quantize/quant_math.h"
#include "ch05_quantize/quantize.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch22_llm_quant/center_head.h"
#include "ch22_llm_quant/perplexity.h"
#include "mini_test.h"
#include "random_gpt.h"

using namespace tnpu;

static void expect_near(double a, double b, double tolerance, const std::string& what) {
  expect(std::fabs(a - b) <= tolerance, what + ": " + std::to_string(a) + " and " + std::to_string(b));
}

// Like GPT-2: a few features are much larger than all others.
static GptWeights random_gpt_with_giants(std::mt19937& rng, int vocab, int context, int heads, int depth, int layers) {
  GptWeights w = random_gpt(rng, vocab, context, heads, depth, layers);
  for (int i = 0; i < 1 + w.width / 8; i++) {
    int feature = static_cast<int>(rng() % static_cast<unsigned>(w.width));
    float factor = rng() % 2 == 0 ? 30.0f : 400.0f;
    for (int t = 0; t < context; t++) w.positions.f32[t * w.width + feature] *= factor;
    for (GptLayer& l : w.layers) l.down_bias.f32[feature] *= factor;
  }
  return w;
}

static void test_by_hand() {
  expect(std::fabs(perplexity_of({0.5, 0.25, 0.125}) - 4) < 1e-9, "2, 4 and 8 choices: 4 on average");
  expect(std::fabs(perplexity_of({0.02, 0.02}) - 50) < 1e-9, "50 equal choices");
  expect(natural_text("1 @,@ 000 people , he said . It is n't <unk> !") == "1,000 people, he said. It isn't it!", "natural text");

  Tensor x = make_tensor(DType::F32, {1, 2, 2});
  x.f32 = {0.5f, 100.0f, -0.25f, -300.0f};
  expect(quantize_tensor(x, {0.01f, 1.0f}).i8 == std::vector<int8_t>({50, 100, -25, -128}), "one scale per feature");
  expect_error([&] { quantize_tensor(x, {1.0f, 1.0f, 1.0f}); }, "one scale per feature");
}

static void test_default_ranges() {
  std::mt19937 rng(1);
  GptWeights w = random_gpt(rng, 20, 6, 2, 4, 2);
  Graph g = build_gpt_graph(w, 6);
  std::vector<Tensor> samples = {embed_tokens(w, random_ids(rng, w, 6), 0, 6), embed_tokens(w, random_ids(rng, w, 6), 0, 6)};
  Ranges r = measure_ranges(g, samples, QuantOptions());
  expect(r.max_abs == calibrate(g, samples) && r.feature_max.empty(), "the same as calibrate()");
  QuantOptions all;
  all.per_feature = true;
  // The input, and per layer: 2 norms, projection, FFN output, 2 sums. Then the last norm.
  expect(measure_ranges(g, samples, all).feature_max.size() == 1 + 2 * 6 + 1, "which values get one scale per feature");
}

static void test_center_head() {
  std::mt19937 rng(2);
  GptWeights w = random_gpt(rng, 20, 8, 2, 4, 1);
  for (int i = 0; i < 20; i++) w.tokens.f32[i * 8] += 50;  // all scores move up and down together
  GptWeights c = center_head(w);
  std::vector<int> ids = random_ids(rng, w, 8);
  Tensor a = run_graph(build_gpt_graph(w, 8), {embed_tokens(w, ids, 0, 8)});
  Tensor b = run_graph(build_gpt_graph(c, 8), {embed_tokens(c, ids, 0, 8)});
  float big_a = 0, big_b = 0;
  for (size_t i = 0; i < a.f32.size(); i++) {
    big_a = std::max(big_a, std::fabs(a.f32[i]));
    big_b = std::max(big_b, std::fabs(b.f32[i]));
  }
  expect(big_b < big_a / 3, "smaller scores");
  Tensor pa = softmax(a), pb = softmax(b);
  for (size_t i = 0; i < pa.f32.size(); i++) expect_near(pa.f32[i], pb.f32[i], 1e-3, "same probabilities");
}

// The largest and the smallest sums must not overflow, and the result must be close to float.
static void test_layer_norm() {
  std::mt19937 rng(3);
  for (int n : {1, 2, 7, 96, 768, 1024, 2000}) {
    std::vector<float> in(static_cast<size_t>(n), 0.01f), out(static_cast<size_t>(n), 0.05f);
    std::vector<float> gain(static_cast<size_t>(n), 1.0f), shift(static_cast<size_t>(n), 0.0f);
    in[static_cast<size_t>(n) / 2] = 20.0f;
    out[static_cast<size_t>(n) / 2] = 0.4f;
    std::vector<int32_t> table = make_layer_norm_table(gain, shift, 1e-5f, in, out);
    for (int round = 0; round < 20; round++) {
      std::vector<int8_t> x(in.size()), y(in.size());
      for (int8_t& v : x) v = round == 0 ? -128 : static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
      if (round == 1) x[in.size() / 2] = 0;
      layer_norm_row_i8(x.data(), n, table.data(), y.data());
      double mean = 0, variance = 0;
      for (size_t c = 0; c < in.size(); c++) mean += static_cast<double>(x[c]) * in[c] / n;
      for (size_t c = 0; c < in.size(); c++) variance += std::pow(static_cast<double>(x[c]) * in[c] - mean, 2) / n;
      for (size_t c = 0; c < in.size(); c++) {
        double real = (static_cast<double>(x[c]) * in[c] - mean) / std::sqrt(variance + 1e-5) / out[c];
        double limited = std::min(127.0, std::max(-128.0, real));
        // The integer weight of a small feature has few digits next to a giant 2000 times as large.
        expect_near(y[c], limited, 1.0 + 0.05 * std::fabs(limited), "close to float");
      }
    }
  }
}

static void test_better_than_one_scale() {
  std::mt19937 rng(4);
  GptWeights w = random_gpt_with_giants(rng, 20, 16, 2, 16, 2);
  std::vector<int> ids = random_ids(rng, w, 16);
  Graph g = build_gpt_graph(w, 16);
  optimize_graph(g);
  Tensor x = embed_tokens(w, ids, 0, 16), exact = run_graph(g, {x});
  auto error = [&](const QuantOptions& o) {
    Tensor y = run_graph(quantize_graph(g, measure_ranges(g, {x}, o)), {x});
    double sum = 0;
    for (size_t i = 0; i < y.f32.size(); i++) sum += std::fabs(double{y.f32[i]} - exact.f32[i]);
    return sum;
  };
  QuantOptions wide;
  wide.per_feature = true;
  expect(error(wide) < 0.6 * error(QuantOptions()), "one scale per feature is much closer to float");
}

static void test_compiled() {
  for (int seed = 0; seed < 24; seed++) {
    std::mt19937 rng(seed);
    auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
    int chunk = pick(1, 5), context = chunk * pick(1, 4);
    GptWeights w = center_head(random_gpt_with_giants(rng, pick(2, 30), context, pick(1, 3), pick(1, 12), pick(1, 2)));
    std::vector<int> text = random_ids(rng, w, 2 * context);
    CompileOptions o;
    o.fuse = pick(0, 1) == 1;
    o.double_buffer = pick(0, 1) == 1;
    o.memory = static_cast<MemStrategy>(pick(0, 2));
    o.sched = static_cast<SchedMode>(pick(0, 2));
    QuantOptions quant;
    quant.per_feature = seed % 6 != 0;
    quant.keep = pick(0, 2) == 0 ? 1.0 : 0.95;
    Graph q = compile_gpt(w, context, text, o, quant).graph;
    CachedPrograms programs = compile_cached_gpt(w, context, chunk, text, o, quant);
    if (seed % 4 == 0) {  // through a file
      std::string file = temp_path("test_llm_quant.tnpu");
      save_program(programs.prefill.program, file);
      programs.prefill.program = load_program(file);
      std::remove(file.c_str());
    }
    CachedGenerator writer(w, programs);
    std::vector<int> ids = random_ids(rng, w, context);
    Tensor expected = run_graph(q, {embed_tokens(w, ids, 0, context)});
    int prompt = pick(1, context);
    std::vector<float> scores = writer.start({ids.begin(), ids.begin() + prompt});
    for (int t = prompt; ; t++) {
      std::vector<float> row(expected.f32.begin() + (t - 1) * w.vocab, expected.f32.begin() + t * w.vocab);
      expect(scores == row, "differs from the interpreter");
      if (t == context) break;
      scores = writer.next(ids[static_cast<size_t>(t)]);
    }
  }
}

int main() {
  return run_tests({{"numbers calculated by hand", test_by_hand},
                    {"default ranges are the old ones", test_default_ranges},
                    {"centered scores, same probabilities", test_center_head},
                    {"LayerNorm with very different scales", test_layer_norm},
                    {"one scale per feature is better", test_better_than_one_scale},
                    {"compiled programs are bit-exact", test_compiled}});
}
