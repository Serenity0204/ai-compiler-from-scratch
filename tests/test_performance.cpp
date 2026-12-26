// Tests for chapter 23: measuring the speed of a model without its weights.
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch21_gpt2/gpt2.h"
#include "ch23_llm_performance/model_shape.h"
#include "common/demo_util.h"
#include "mini_test.h"

using namespace tnpu;

// The real weights and nonsense must give programs that take exactly the same time.
static void test_only_shapes_matter() {
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  std::vector<int> text = Characters("models/mini_gpt.vocab").encode(read_text_file("models/mini_gpt.valid.txt"));
  text.resize(128);
  QuantOptions quant;
  quant.per_feature = true;
  CompileOptions o;
  CachedPrograms real = compile_cached_gpt(w, 64, 16, text, o, quant);
  auto timing_of = [&](int tokens, bool scores) {
    return timing(compile_int8_graph(graph_for_timing(build_cached_gpt_graph(w, tokens, 64, scores)), o));
  };
  SimStats prefill = timing_of(16, false), decode = timing_of(1, true);
  expect(prefill.total_cycles == timing(real.prefill).total_cycles, "prefill takes the same time");
  expect(decode.total_cycles == timing(real.decode).total_cycles, "decode takes the same time");
  expect(decode.dram_read_bytes == timing(real.decode).dram_read_bytes, "decode moves the same bytes");
}

static void test_bottlenecks() {
  GptWeights w = small_shape();
  Graph prefill = graph_for_timing(build_cached_gpt_graph(w, 64, 256, false));
  Graph decode = graph_for_timing(build_cached_gpt_graph(w, 1, 256, true));
  auto cycles = [&](const Graph& g, int mxu, int bandwidth) {
    CompileOptions o;
    o.hw = large_chip();
    o.hw.mxu_rows = o.hw.mxu_cols = mxu;
    o.hw.dram_bytes_per_cycle = bandwidth;
    return static_cast<double>(timing(compile_int8_graph(g, o)).total_cycles);
  };
  double multipliers = cycles(decode, 32, 16) / cycles(decode, 64, 16), bandwidth = cycles(decode, 32, 16) / cycles(decode, 32, 32);
  expect(bandwidth > 1.4 && multipliers < 1.1, "writing text needs bandwidth, not multipliers");
  expect(cycles(prefill, 16, 64) / cycles(prefill, 32, 64) > 1.5, "reading text needs multipliers");
}

int main() {
  return run_tests({{"only the shapes matter", test_only_shapes_matter}, {"what limits the speed", test_bottlenecks}});
}
