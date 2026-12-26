// Chapter 21 demo: the real GPT-2. The first three parts work without downloading anything.
#include <algorithm>
#include <chrono>
#include <cstdio>

#include "ch04_passes/passes.h"
#include "ch15_transformer/tiny_gpt.h"
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch21_gpt2/bpe.h"
#include "ch21_gpt2/cached_interpreter.h"
#include "ch21_gpt2/gpt2.h"
#include "common/demo_util.h"

using namespace tnpu;

// Tokens between bars, a space as "_".
static std::string show(const BpeTokenizer& bpe, const std::vector<int>& ids) {
  std::string s = "|";
  for (int id : ids) {
    for (char c : bpe.token(id)) s += c == ' ' ? '_' : c;
    s += "|";
  }
  return s;
}

// How such a list of merges is made: count all neighbours, merge the most common pair, repeat.
static void learn_by_hand() {
  std::printf("== 1. Learning merges from 7 words ==\n");
  using Word = std::vector<std::string>;
  Word low = {"l", "o", "w"}, lowest = {"l", "o", "w", "e", "s", "t"}, newest = {"n", "e", "w", "e", "s", "t"};
  std::vector<Word> words = {low, low, low, lowest, lowest, newest, newest};
  for (int step = 1; step <= 4; step++) {
    std::vector<std::pair<std::pair<std::string, std::string>, int>> counts;  // in the order of appearance
    for (const Word& w : words) {
      for (size_t i = 0; i + 1 < w.size(); i++) {
        std::pair<std::string, std::string> pair = {w[i], w[i + 1]};
        auto it = std::find_if(counts.begin(), counts.end(), [&](const auto& c) { return c.first == pair; });
        if (it == counts.end()) counts.push_back({pair, 1});
        else it->second++;
      }
    }
    auto best = counts[0];
    for (const auto& c : counts) {
      if (c.second > best.second) best = c;
    }
    for (Word& w : words) {
      for (size_t i = 0; i + 1 < w.size(); i++) {
        if (w[i] != best.first.first || w[i + 1] != best.first.second) continue;
        w[i] += w[i + 1];
        w.erase(w.begin() + static_cast<int64_t>(i) + 1);
      }
    }
    std::printf("  merge %d: %s + %s (%d times)\n", step, best.first.first.c_str(), best.first.second.c_str(), best.second);
  }
  std::printf("  lowest ->");
  for (const std::string& part : words[3]) std::printf(" %s", part.c_str());
  std::printf("\n\n");
}

static double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
  BpeTokenizer bpe("models/gpt2_merges.txt");
  learn_by_hand();
  std::printf("== 2. One word, step by step ==\n");
  std::vector<std::vector<int>> log;
  bpe.encode_word(" lowest", &log);
  for (size_t i = 0; i < log.size(); i++) {
    std::printf("  step %d  %-20s", static_cast<int>(i), show(bpe, log[i]).c_str());
    if (i + 1 < log.size()) {
      size_t k = 0;
      while (log[i][k] == log[i + 1][k]) k++;
      std::printf("merge no. %d", log[i + 1][k] - 255);
    }
    std::printf("\n");
  }

  std::printf("\n== 3. Whole sentences ==\n");
  std::printf("  %d tokens in the vocabulary\n", bpe.size());
  for (const char* text : {"Hello, world!", "It's 2024.", "unbelievable", " antidisestablishmentarianism", "\u4f60\u597d"}) {
    std::vector<int> ids = bpe.encode(text);
    std::string numbers, tokens = show(bpe, ids);
    for (int id : ids) numbers += " " + std::to_string(id);
    if (std::string(text) == "\u4f60\u597d") tokens = std::to_string(ids.size()) + " tokens for 6 bytes";
    std::printf("  %-32s%s\n    ids:%s\n", text, tokens.c_str(), numbers.c_str());
    if (bpe.decode(ids) != text) return 1;
  }
  if (!have_gpt2()) {
    std::printf("\nThe rest needs the weights of GPT-2 (548 MB):\n  python3 steps/ch21_gpt2/download.py\n");
    return 0;
  }

  std::printf("\n== 4. The real weights, in float32 ==\n");
  GptWeights w = load_gpt(gpt2_file("gpt2.tgpt"));
  std::printf("  %d layers, %d heads, width %d, context %d, vocabulary %d\n", static_cast<int>(w.layers.size()), w.heads,
              w.width, w.context, w.vocab);
  const int context = 256, chunk = 64;
  Graph one = build_cached_gpt_graph(w, 1, context, true);
  optimize_graph(one);
  CachedInterpreter f32(one);
  std::vector<int> prompt = bpe.encode("The capital of France is");
  Tensor scores;
  for (int id : prompt) scores = f32.run(embed_tokens(w, {id}, f32.position(), 1));
  std::vector<int> best(static_cast<size_t>(w.vocab));
  for (size_t i = 0; i < best.size(); i++) best[i] = static_cast<int>(i);
  std::partial_sort(best.begin(), best.begin() + 3, best.end(), [&](int a, int b) { return scores.f32[a] > scores.f32[b]; });
  std::printf("  \"The capital of France is\" ->");
  for (int i = 0; i < 3; i++) std::printf(" '%s' %.2f", bpe.token(best[i]).c_str(), scores.f32[best[i]]);
  std::mt19937 rng(1);
  Sampling s;
  s.top_k = 40;
  std::vector<int> ids = prompt;
  while (ids.size() < 45) {
    ids.push_back(pick_word(scores.f32, s.temperature, s.top_k, rng));
    scores = f32.run(embed_tokens(w, {ids.back()}, f32.position(), 1));
  }
  std::printf("\n  %s\n", bpe.decode(ids).c_str());

  std::printf("\n== 5. Compile it for a larger chip ==\n");
  CompileOptions o;
  o.hw = large_chip();
  std::printf("  %dx%d MXU, %d VPU lanes, %d KB scratchpad, %d bytes of DRAM per cycle\n", o.hw.mxu_rows, o.hw.mxu_cols,
              o.hw.vpu_lanes, o.hw.spm_bytes / 1024, o.hw.dram_bytes_per_cycle);
  std::vector<int> text = bpe.encode(read_text_file(gpt2_file("wikitext_valid.txt")));
  text.resize(2 * context);
  CachedPrograms p = compile_cached_gpt(w, context, chunk, text, o);
  for (const CompileResult* r : {&p.prefill, &p.decode}) {
    SimStats t = timing(*r);
    std::printf("  %-8s %5d instructions, %7lld cycles for %2d new token(s)\n", r == &p.prefill ? "prefill" : "decode",
                static_cast<int>(r->program.instrs.size()), static_cast<long long>(t.total_cycles), r->program.input_shape[1]);
  }
  double constants = static_cast<double>(p.prefill.program.constants.size());
  std::printf("  DRAM: %.1f MB of constants, %.1f MB of cache, %.1f MB in total\n", constants / 1e6,
              static_cast<double>(p.prefill.cache_bytes) / 1e6, static_cast<double>(p.prefill.program.dram_bytes) / 1e6);
  double start = seconds();
  compile_int8_graphs({p.prefill.graph, p.decode.graph}, o);
  std::printf("  the back end needs %.1f seconds for both programs\n", seconds() - start);

  std::printf("\n== 6. And now in int8, on the chip ==\n");
  CachedGenerator chip(w, p);
  std::printf("  %s\n", bpe.decode(chip.generate(prompt, 20, s)).c_str());
  CachedInterpreter i8(p.decode.graph);
  CachedGenerator again(w, p);
  int same = 0;
  for (size_t i = 0; i < prompt.size(); i++) {
    std::vector<float> a = i8.run(embed_tokens(w, {prompt[i]}, static_cast<int>(i), 1)).f32;
    same += a == (i == 0 ? again.start({prompt[0]}) : again.next(prompt[i]));
  }
  std::printf("  bit-exact with the interpreter: %d of %d positions\n", same, static_cast<int>(prompt.size()));
  return same == static_cast<int>(prompt.size()) ? 0 : 1;
}
