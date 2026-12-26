// Chapter 22 demo: why simple int8 quantization destroys GPT-2, and three repairs.
//   ch22_llm_quant [windows]    how many pieces of 256 tokens to measure (default 4)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "ch03_interpreter/host_kernels.h"
#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch21_gpt2/bpe.h"
#include "ch21_gpt2/cached_interpreter.h"
#include "ch21_gpt2/gpt2.h"
#include "ch22_llm_quant/center_head.h"
#include "ch22_llm_quant/perplexity.h"
#include "common/demo_util.h"

using namespace tnpu;

static void perplexity_by_hand() {
  std::printf("== 1. Perplexity by hand ==\n");
  std::printf("  probabilities 1/2, 1/4, 1/8 -> perplexity %.0f\n", perplexity_of({0.5, 0.25, 0.125}));
  std::printf("  probabilities 1/50, 1/50    -> perplexity %.0f\n", perplexity_of({0.02, 0.02}));
}

static void scales_by_hand() {
  std::printf("\n== 2. One giant ruins all others ==\n");
  Tensor x = make_tensor(DType::F32, {1, 1, 4});
  x.f32 = {0.5f, -0.3f, 0.8f, 254.0f};
  std::vector<float> own = {0.01f, 0.01f, 0.01f, 2.0f};
  Tensor a = quantize_tensor(x, 2.0f), b = quantize_tensor(x, own);
  std::printf("  feature      real   one scale 2.0       own scale\n");
  for (int i = 0; i < 4; i++) {
    std::printf("     %d       %6.1f   %4d -> %6.1f   %4d x %.2f -> %6.1f\n", i, x.f32[i], a.i8[i], 2.0f * a.i8[i],
                b.i8[i], own[static_cast<size_t>(i)], own[static_cast<size_t>(i)] * b.i8[i]);
  }
  float w[4] = {2, 1, 3, 0.5f};
  double real = 0, small = 0, right = 0;
  std::printf("  weights that absorb the scales:");
  for (size_t i = 0; i < 4; i++) {
    std::printf(" %.2f", w[i] * own[i]);
    real += w[i] * x.f32[i];
    small += w[i] * 2.0f * a.i8[i];
    right += w[i] * own[i] * b.i8[i];
  }
  std::printf("\n  dot product: real %.1f, one scale %.1f, own scales %.1f\n", real, small, right);
}

static void center_by_hand() {
  std::printf("\n== 3. Softmax only sees differences ==\n");
  Tensor x = make_tensor(DType::F32, {2, 3});
  x.f32 = {303, 301, 296, 3, 1, -4};
  Tensor p = softmax(x);
  for (int r = 0; r < 2; r++) {
    std::printf("  scores %3.0f %3.0f %3.0f -> %.3f %.3f %.3f\n", x.f32[r * 3], x.f32[r * 3 + 1], x.f32[r * 3 + 2],
                p.f32[r * 3], p.f32[r * 3 + 1], p.f32[r * 3 + 2]);
  }
}

static void cut_by_hand() {
  std::printf("\n== 4. Cutting off the rarest numbers ==\n");
  Tensor x = make_tensor(DType::F32, {10000});  // 9999 numbers between -1 and 1, and one 25.4
  for (int i = 0; i < 9999; i++) x.f32[i] = static_cast<float>(i - 4999) / 4999.0f;
  x.f32[9999] = 25.4f;
  for (float limit : {25.4f, 1.0f}) {
    float scale = limit / 127;
    Tensor y = dequantize_tensor(quantize_tensor(x, scale), scale);
    double sum = 0;
    for (int i = 0; i < 9999; i++) sum += std::fabs(y.f32[i] - x.f32[i]);
    std::printf("  limit %4.1f: scale %.4f, average error %.4f, and 25.4 becomes %.1f\n", limit, scale, sum / 9999,
                y.f32[9999]);
  }
}

struct Repair {
  const char* name;
  bool center;
  QuantOptions options;
};
static std::vector<Repair> repairs() {
  QuantOptions plain, wide, all;
  wide.per_feature = all.per_feature = true;
  all.keep = 0.9999;
  return {{"int8, one scale per value", false, plain}, {"+ one scale per feature", false, wide},
          {"+ centered output layer", true, wide}, {"+ cut around GELU", true, all}};
}

static void ladder(const GptWeights& w, const std::vector<int>& text, const std::vector<int>& calibration, int tokens,
                   int windows) {
  Graph g = build_gpt_graph(w, tokens);
  optimize_graph(g);
  std::printf("  %-28s %9.2f\n", "float32", measure_perplexity(w, g, text, windows));
  std::vector<Tensor> samples;
  for (size_t at = 0; at + static_cast<size_t>(tokens) <= calibration.size(); at += static_cast<size_t>(tokens)) {
    samples.push_back(embed_tokens(w, {calibration.begin() + at, calibration.begin() + at + tokens}, 0, tokens));
  }
  for (const Repair& r : repairs()) {
    GptWeights changed = r.center ? center_head(w) : w;
    g = build_gpt_graph(changed, tokens);
    optimize_graph(g);
    Graph q = quantize_graph(g, measure_ranges(g, samples, r.options));
    std::printf("  %-28s %9.2f\n", r.name, measure_perplexity(changed, q, text, windows));
    std::fflush(stdout);
  }
}

// Where are the giants? The largest absolute value of every feature, sorted.
static void find_giants(const GptWeights& w, const std::vector<int>& ids) {
  Graph g = build_gpt_graph(w, static_cast<int>(ids.size()));
  std::map<int, Tensor> all = run_graph_all(g, {embed_tokens(w, ids, 0, static_cast<int>(ids.size()))});
  std::printf("  value       typical feature   largest feature       ratio\n");
  int64_t zeros = 0, count = 0;
  float rare_limit = 1, rare_most = 0;
  std::string rare_name;
  double lost = 0, rows = 0;
  for (const auto& entry : all) {
    const std::string& name = g.values[entry.first].name;
    const Tensor& t = entry.second;
    if (name == "h0.add2" || name == "h5.add2" || name == "h11.add2" || name == "norm") {
      std::vector<std::pair<float, int>> most(static_cast<size_t>(t.shape.back()));
      for (size_t i = 0; i < t.f32.size(); i++) {
        auto& m = most[i % most.size()];
        m = {std::max(m.first, std::fabs(t.f32[i])), static_cast<int>(i % most.size())};
      }
      std::sort(most.begin(), most.end());
      float middle = most[most.size() / 2].first;
      std::printf("  %-9s   %15.1f   %7.1f (no. %3d)   %7.0f\n", name.c_str(), middle, most.back().first,
                  most.back().second, most.back().first / middle);
    }
    if (name.find(".up") != std::string::npos && !g.values[entry.first].is_const) {  // the input of a GELU
      std::vector<float> size;
      for (float v : t.f32) size.push_back(std::fabs(v));
      std::sort(size.begin(), size.end());
      float limit = size[size.size() - 1 - size.size() / 10000];
      if (size.back() / limit > rare_most / rare_limit) {
        rare_limit = limit;
        rare_most = size.back();
        rare_name = name;
      }
    }
    if (name.find("softmax") != std::string::npos) {  // attention numbers that an int8 cannot show
      int length = t.shape.back();
      for (int64_t i = 0; i < t.size(); i++) {
        if (i % length > i / length % length) continue;
        count++;
        if (t.f32[i] < 0.5f / 127) {
          zeros++;
          lost += t.f32[i];
        }
      }
      rows += t.shape[1];
    }
  }
  std::printf("  %s: 99.99%% of all numbers are below %.1f, but the largest is %.1f\n", rare_name.c_str(), rare_limit, rare_most);
  std::printf("  attention: %.0f%% of the numbers become 0 in int8, together they are %.0f%% of the attention\n",
              100.0 * static_cast<double>(zeros) / static_cast<double>(count), 100 * lost / rows);
}

int main(int argc, char** argv) {
  int windows = argc > 1 ? std::max(1, std::atoi(argv[1])) : 4;
  perplexity_by_hand();
  scales_by_hand();
  center_by_hand();
  cut_by_hand();

  std::printf("\n== 5. The mini GPT ==\n");
  GptWeights mini = load_gpt("models/mini_gpt.tgpt");
  std::vector<int> play = Characters("models/mini_gpt.vocab").encode(read_text_file("models/mini_gpt.valid.txt"));
  ladder(mini, play, {play.end() - 512, play.end()}, 64, 32);

  if (!have_gpt2()) {
    std::printf("\nThe rest needs the weights of GPT-2 (548 MB):\n  python3 steps/ch21_gpt2/download.py\n");
    return 0;
  }
  BpeTokenizer bpe("models/gpt2_merges.txt");
  GptWeights w = load_gpt(gpt2_file("gpt2.tgpt"));
  const int context = 256;
  std::vector<int> text = bpe.encode(natural_text(read_text_file(gpt2_file("wikitext_test.txt"))));
  std::vector<int> calibration = bpe.encode(natural_text(read_text_file(gpt2_file("wikitext_valid.txt"))));
  calibration.resize(8 * context);

  std::printf("\n== 6. The giants of GPT-2 ==\n");
  find_giants(w, {calibration.begin(), calibration.begin() + context});

  std::printf("\n== 7. Perplexity of GPT-2 on %d x %d tokens ==\n", windows, context);
  ladder(w, text, calibration, context, windows);

  std::printf("\n== 8. On the chip ==\n");
  CompileOptions o;
  o.hw = large_chip();
  Repair best = repairs().back();
  GptWeights centered = center_head(w);
  CachedPrograms p = compile_cached_gpt(centered, context, 64, calibration, o, best.options);
  std::printf("  prefill %lld cycles, decode %lld cycles\n", static_cast<long long>(timing(p.prefill).total_cycles),
              static_cast<long long>(timing(p.decode).total_cycles));
  std::vector<int> prompt = bpe.encode("The capital of France is");
  Sampling s;
  s.top_k = 40;
  CachedGenerator chip(centered, p);
  std::printf("  %s\n", bpe.decode(chip.generate(prompt, 40, s)).c_str());
  CachedInterpreter i8(p.decode.graph);
  CachedGenerator again(centered, p);
  int same = 0;
  for (size_t i = 0; i < prompt.size(); i++) {
    std::vector<float> a = i8.run(embed_tokens(centered, {prompt[i]}, static_cast<int>(i), 1)).f32;
    same += a == (i == 0 ? again.start({prompt[0]}) : again.next(prompt[i]));
  }
  std::printf("  bit-exact with the interpreter: %d of %d positions\n", same, static_cast<int>(prompt.size()));
  return same == static_cast<int>(prompt.size()) ? 0 : 1;
}
