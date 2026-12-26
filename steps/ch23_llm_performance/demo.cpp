// Chapter 23 demo: where does the time of a language model go, and what would make it faster?
// Needs no weights: the speed depends only on the shapes.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ch19_mini_gpt/gpt_graph.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch21_gpt2/gpt2.h"
#include "ch23_llm_performance/model_shape.h"
#include "common/demo_util.h"

using namespace tnpu;

static const double kClock = 1e9;  // assumption: 1 GHz, one cycle per nanosecond
static const int kContext = 256;

static SimStats measure(const Graph& g, const CompileOptions& o) { return timing(compile_int8_graph(g, o)); }
static double bytes_of(const SimStats& t) { return static_cast<double>(t.dram_read_bytes + t.dram_write_bytes); }
static double cycles_of(const SimStats& t) { return static_cast<double>(t.total_cycles); }
static double percent(int64_t part, const SimStats& t) { return 100.0 * static_cast<double>(part) / cycles_of(t); }

static void by_hand() {
  std::printf("== 1. Two limits, by hand ==\n");
  double dishes = 100, cook = 100, supply = 10;
  std::printf("  the cook manages %.0f dishes per hour, the delivery of vegetables only %.0f\n", cook, supply);
  std::printf("  %.0f dishes take max(%.0f / %.0f, %.0f / %.0f) = %.0f hours\n\n", dishes, dishes, cook, dishes, supply,
              std::max(dishes / cook, dishes / supply));
}

int main() {
  by_hand();
  bool small = std::getenv("TNPU_SKIP_GPT2") != nullptr;  // for the automatic tests
  GptWeights w = small ? small_shape() : gpt2_shape();
  CompileOptions best;
  best.hw = large_chip();
  Graph decode = graph_for_timing(build_cached_gpt_graph(w, 1, kContext, true));
  Graph prefill = graph_for_timing(build_cached_gpt_graph(w, 64, kContext, false));
  SimStats d = measure(decode, best), p = measure(prefill, best);

  std::printf("== 2. GPT-2: prefill and decode ==\n");
  std::printf("              tokens     cycles   MXU busy  DMA busy  VPU busy   million MACs   MB moved\n");
  for (const SimStats* t : {&p, &d}) {
    std::printf("  %-10s  %6d %10lld    %5.1f%%    %5.1f%%    %5.1f%%   %12.0f   %8.1f\n", t == &p ? "prefill" : "decode",
                t == &p ? 64 : 1, static_cast<long long>(t->total_cycles), percent(t->busy_cycles[MXU], *t),
                percent(t->busy_cycles[DMA], *t), percent(t->busy_cycles[VPU], *t), static_cast<double>(t->macs) / 1e6,
                bytes_of(*t) / 1e6);
  }
  std::printf("  at 1 GHz: read %.0f tokens per second, write %.0f tokens per second\n", 64 * kClock / cycles_of(p),
              kClock / cycles_of(d));

  std::printf("\n== 3. The roofline: MACs per byte decide ==\n");
  std::printf("  limits of the chip: %d MACs per cycle, %d bytes per cycle\n", best.hw.mxu_rows * best.hw.mxu_cols,
              best.hw.dram_bytes_per_cycle);
  std::printf("  tokens at once   MACs per byte   limit   reached   cycles per token\n");
  for (int tokens : {1, 4, 16, 64, 256}) {
    SimStats t = tokens == 64 ? p : measure(graph_for_timing(build_cached_gpt_graph(w, tokens, kContext, false)), best);
    double macs = static_cast<double>(t.macs), density = macs / bytes_of(t);
    double limit = std::min<double>(best.hw.mxu_rows * best.hw.mxu_cols, density * best.hw.dram_bytes_per_cycle);
    std::printf("  %14d   %13.1f   %5.0f   %7.0f   %16.0f\n", tokens, density, limit, macs / cycles_of(t),
                cycles_of(t) / tokens);
    std::fflush(stdout);
  }

  std::printf("\n== 4. A better chip? ==\n");
  std::printf("                              prefill   faster      decode   faster\n");
  auto chip = [&](const char* name, const HwConfig& hw) {
    CompileOptions o = best;
    o.hw = hw;
    SimStats a = measure(prefill, o), b = measure(decode, o);
    std::printf("  %-24s %10lld   %5.2fx  %10lld   %5.2fx\n", name, static_cast<long long>(a.total_cycles),
                cycles_of(p) / cycles_of(a), static_cast<long long>(b.total_cycles), cycles_of(d) / cycles_of(b));
    std::fflush(stdout);
  };
  HwConfig hw = best.hw;
  hw.mxu_rows = hw.mxu_cols = 128;
  chip("4x the multipliers", hw);
  hw = best.hw;
  hw.dram_bytes_per_cycle *= 2;
  chip("2x the DRAM bandwidth", hw);
  hw.dram_bytes_per_cycle *= 2;
  chip("4x the DRAM bandwidth", hw);
  hw = best.hw;
  hw.spm_bytes *= 4;
  chip("4x the scratchpad", hw);

  std::printf("\n== 5. Read 64 tokens, write 64 tokens: every optimization ==\n");
  std::printf("                                       prefill      decode      total   faster   buffers\n");
  CompileOptions o = best;
  o.fuse = o.double_buffer = false;
  o.memory = MemStrategy::Naive;
  o.sched = SchedMode::Serial;
  double first = 0;
  auto row = [&](const char* name, double a, double b, double buffers) {
    double total = a + 64 * b;
    if (first == 0) first = total;
    std::printf("  %-32s %9.2f M  %8.2f M  %7.1f M   %5.1fx   %4.1f MB\n", name, a / 1e6, b / 1e6, total / 1e6, first / total,
                buffers / 1e6);
    std::fflush(stdout);
  };
  // Without a cache, the program has to read the whole text again for every new token.
  CompileResult whole = compile_int8_graph(graph_for_timing(build_cached_gpt_graph(w, kContext, kContext, false)), o);
  row("nothing", 0, cycles_of(timing(whole)), static_cast<double>(whole.arena_bytes));
  auto cached = [&](const char* name) {
    CompileResult a = compile_int8_graph(prefill, o);
    row(name, cycles_of(timing(a)), cycles_of(measure(decode, o)), static_cast<double>(a.arena_bytes));
  };
  cached("+ KV cache");
  o.fuse = true;
  cached("+ fusion");
  o.memory = MemStrategy::GreedyBySize;
  cached("+ memory planning");
  o.sched = SchedMode::InOrder;
  cached("+ engines in parallel");
  o.sched = SchedMode::List;
  o.double_buffer = true;
  cached("+ double buffering, scheduling");

  std::printf("\n== 6. Calculated, not simulated ==\n");
  double cache = 0;  // K and V of all layers
  for (int id : decode.inputs) {
    if (decode.is_cache(id)) cache += static_cast<double>(num_elements(decode.values[id].shape));
  }
  double weights = bytes_of(d) - cache, bandwidth = best.hw.dram_bytes_per_cycle;
  std::printf("  one token now:       %5.1f MB of weights + %.1f MB of cache -> %4.0f tokens per second\n", weights / 1e6,
              cache / 1e6, kClock / ((weights + cache) / bandwidth));
  std::printf("  weights with 4 bits: %5.1f MB of weights + %.1f MB of cache -> %4.0f tokens per second\n", weights / 2e6,
              cache / 1e6, kClock / ((weights / 2 + cache) / bandwidth));
  std::printf("  8 users at once:     %5.1f MB of weights + %.1f MB of cache -> %4.0f tokens per second\n", weights / 1e6,
              8 * cache / 1e6, 8 * kClock / ((weights + 8 * cache) / bandwidth));
  return 0;
}
