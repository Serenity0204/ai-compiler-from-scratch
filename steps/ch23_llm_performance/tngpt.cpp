// tngpt - continues a text with a GPT that was compiled for TinyNPU.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "ch15_transformer/tiny_gpt.h"  // pick_word()
#include "ch19_mini_gpt/characters.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch21_gpt2/bpe.h"
#include "ch21_gpt2/gpt2.h"
#include "ch22_llm_quant/center_head.h"
#include "ch22_llm_quant/perplexity.h"  // natural_text()

using namespace tnpu;

static const char* kUsage =
    "usage: tngpt [options] \"TEXT\"\n"
    "  --model NAME       mini: 0.35M parameters, writes Shakespeare one character at a time (default)\n"
    "                     gpt2: 124M parameters, has to be downloaded first\n"
    "  --tokens N         how many tokens to write (default: 200 for mini, 40 for gpt2)\n"
    "  --temperature T    0 always takes the most probable token (default: 0.8)\n"
    "  --top-k K          choose among the K most probable tokens (default: 20 for mini, 40 for gpt2)\n"
    "  --seed N           another seed writes another text (default: 1)\n"
    "  --profile          print sizes and cycles\n";

// Everything that is different between the two models.
struct Model {
  GptWeights weights;
  std::vector<int> prompt, calibration;
  std::function<std::string(int)> show;  // token -> text
  int end = -1;                          // the token that ends a document, if there is one
  int context = 0, chunk = 0;
  CompileOptions compile;
  QuantOptions quant;
};

static Model load_mini(const std::string& text) {
  Model m;
  m.weights = load_gpt("models/mini_gpt.tgpt");
  Characters characters("models/mini_gpt.vocab");
  for (char c : text) check(static_cast<unsigned char>(c) < 128, "the mini model knows only English letters");
  m.prompt = characters.encode(text);
  m.context = m.weights.context;
  m.chunk = 16;
  m.calibration = characters.encode(read_text_file("models/mini_gpt.valid.txt").substr(0, static_cast<size_t>(16 * m.context)));
  m.show = [characters](int id) { return characters.decode({id}); };
  return m;
}

static Model load_gpt2(const std::string& text) {
  check(std::ifstream(gpt2_file("gpt2.tgpt")).good() && std::ifstream(gpt2_file("wikitext_valid.txt")).good(),
        "the weights of GPT-2 are missing. Download them (548 MB): python3 steps/ch21_gpt2/download.py");
  Model m;
  BpeTokenizer bpe("models/gpt2_merges.txt");
  m.prompt = bpe.encode(text);
  m.context = 256;
  m.chunk = 64;
  m.calibration = bpe.encode(natural_text(read_text_file(gpt2_file("wikitext_valid.txt"))));
  m.calibration.resize(static_cast<size_t>(8 * m.context));
  m.show = [bpe](int id) { return bpe.token(id); };
  m.end = bpe.end_of_text();
  m.compile.hw = large_chip();
  // The three repairs of chapter 22. Without them, int8 destroys this model.
  m.weights = center_head(load_gpt(gpt2_file("gpt2.tgpt")));
  m.quant.per_feature = true;
  m.quant.keep = 0.9999;
  return m;
}

static double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  std::string name = "mini", text;
  int tokens = -1, top_k = -1;
  Sampling s;
  bool profile = false;
  try {
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto value = [&] {
        check(i + 1 < argc, a + " needs a value");
        return std::string(argv[++i]);
      };
      auto number = [&](int least) {
        std::string v = value();
        size_t used = 0;
        int n = 0;
        try { n = std::stoi(v, &used); } catch (const std::exception&) { used = 0; }
        check(used == v.size() && used > 0 && n >= least, a + ": '" + v + "' is not a number from " + std::to_string(least));
        return n;
      };
      if (a == "-h" || a == "--help") { std::printf("%s", kUsage); return 0; }
      else if (a == "--model") name = value();
      else if (a == "--tokens") tokens = number(1);
      else if (a == "--temperature") {
        std::string v = value();
        size_t used = 0;
        try { s.temperature = std::stof(v, &used); } catch (const std::exception&) { used = 0; }
        check(used == v.size() && used > 0 && s.temperature >= 0, a + ": '" + v + "' is not a number from 0");
      }
      else if (a == "--top-k") top_k = number(1);
      else if (a == "--seed") s.seed = static_cast<unsigned>(number(0));
      else if (a == "--profile") profile = true;
      else if (a.rfind("--", 0) == 0) check(false, "unknown option " + a);
      else text += (text.empty() ? "" : " ") + a;
    }
    if (text.empty()) { std::fprintf(stderr, "%s", kUsage); return 2; }
    check(name == "mini" || name == "gpt2", "unknown model '" + name + "': use mini or gpt2");
    bool mini = name == "mini";
    if (tokens < 0) tokens = mini ? 200 : 40;
    s.top_k = top_k > 0 ? top_k : mini ? 20 : 40;

    double start = seconds();
    Model m = mini ? load_mini(text) : load_gpt2(text);
    if (!mini) std::fprintf(stderr, "quantizing and compiling GPT-2 ...\n");
    CachedPrograms p = compile_cached_gpt(m.weights, m.context, m.chunk, m.calibration, m.compile, m.quant);
    double compiled = seconds();

    // Print every token as soon as the chip has chosen it.
    CachedGenerator chip(m.weights, p);
    std::vector<int> ids = m.prompt;
    std::mt19937 rng(s.seed);
    std::printf("%s", text.c_str());
    int written = 0;
    int64_t prompt_cycles = 0;
    while (written < tokens) {
      std::vector<float> scores;
      bool full = chip.position() == m.context;
      if (written == 0 || full) {  // a full cache: start again with the last half of the text
        size_t keep = std::min(ids.size(), static_cast<size_t>(full ? m.context / 2 : m.context));
        scores = chip.start({ids.end() - static_cast<int64_t>(keep), ids.end()});
      } else {
        scores = chip.next(ids.back());
      }
      if (written == 0) prompt_cycles = chip.prefill_cycles();
      ids.push_back(pick_word(scores, s.temperature, s.top_k, rng));
      written++;
      if (ids.back() == m.end) break;
      std::printf("%s", m.show(ids.back()).c_str());
      std::fflush(stdout);
    }
    std::printf("\n");

    if (profile) {
      const Program& decode = p.decode.program;
      std::printf("\nchip      %dx%d MXU, %d KB scratchpad, %d bytes of DRAM per cycle\n", decode.hw.mxu_rows, decode.hw.mxu_cols,
                  decode.hw.spm_bytes / 1024, decode.hw.dram_bytes_per_cycle);
      std::printf("programs  prefill %zu instructions for %d tokens, decode %zu instructions for 1 token\n",
                  p.prefill.program.instrs.size(), p.chunk, decode.instrs.size());
      std::printf("memory    %.2f MB constants, %.2f MB KV cache\n", static_cast<double>(p.prefill.program.constants.size()) / 1e6,
                  static_cast<double>(p.prefill.cache_bytes) / 1e6);
      std::printf("cycles    %lld to read the prompt (%zu tokens), %lld for every new token\n",
                  static_cast<long long>(prompt_cycles), m.prompt.size(),
                  static_cast<long long>(chip.decode_cycles() / written));
      std::printf("this computer needed %.1f s to compile and %.1f s to simulate\n", compiled - start, seconds() - compiled);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tngpt: error: %s\n", e.what());
    return 1;
  }
  return 0;
}
