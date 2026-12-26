// Chapter 20 demo: the mini GPT remembers K and V instead of computing them again and again.
#include <cstdio>

#include "ch03_interpreter/interpreter.h"
#include "ch08_memory/views.h"
#include "ch19_mini_gpt/characters.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "common/demo_util.h"

using namespace tnpu;

static long long ll(int64_t v) { return static_cast<long long>(v); }

// One feature per token, room for 4 tokens, 2 of them are already there.
static void append_by_hand() {
  std::printf("== 1. Append by hand ==\n");
  Graph g;
  int x = g.add_input("x", {1, 1, 2}), cache = g.add_input("cache", {1, 4, 2});
  Attrs a;
  a.axis = 1;
  g.outputs.push_back(g.add_node(OpKind::Append, "all", {cache, g.add_node(OpKind::Relu, "k", {x})}, a));
  Tensor memory = make_tensor(DType::F32, {1, 4, 2}), token = make_tensor(DType::F32, {1, 1, 2});
  auto print = [&](const char* title) {
    std::printf("  %-22s", title);
    for (int r = 0; r < 4; r++) std::printf(" [%g %g]", memory.f32[2 * r], memory.f32[2 * r + 1]);
    std::printf("\n");
  };
  memory.f32 = {1, 2, 3, 4, 0, 0, 0, 0};
  print("position 2, before:");
  for (int i = 0; i < 2; i++) {
    g.position = 2 + i;
    token.f32 = {5.0f + 2 * static_cast<float>(i), 6.0f + 2 * static_cast<float>(i)};
    memory = run_graph_all(g, {token, memory}).at(g.outputs[0]);
    print(i == 0 ? "after the 3rd token:" : "after the 4th token:");
  }
  assign_views(g);
  const Value& k = g.values[g.nodes[0].output];
  std::printf("  address of the new row = start of the cache + position x %d bytes, position 0 to %d\n\n", k.view_step,
              max_position(g));
}

int main() {
  append_by_hand();

  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  Characters characters("models/mini_gpt.vocab");
  std::vector<int> text = characters.encode(read_text_file("models/mini_gpt.valid.txt"));
  int context = w.context, chunk = 16;
  std::vector<int> calibration(text.begin(), text.begin() + 16 * context);
  CompileOptions o;
  CompileResult full = compile_gpt(w, context, calibration, o);
  CachedPrograms programs = compile_cached_gpt(w, context, chunk, calibration, o);

  std::printf("== 2. Two programs, one memory ==\n");
  const CompileResult* both[2] = {&programs.prefill, &programs.decode};
  for (const CompileResult* r : both) {
    SimStats s = timing(*r);
    std::printf("  %-8s %2d tokens in, %-11s %3d instructions, %5lld cycles = %5lld per token\n", r == both[0] ? "prefill" : "decode",
                r->program.input_shape[1], r->program.output_shape.empty() ? "no scores," : "scores out,",
                static_cast<int>(r->program.instrs.size()), ll(s.total_cycles),
                ll(s.total_cycles / r->program.input_shape[1]));
  }
  int64_t constants = static_cast<int64_t>(programs.prefill.program.constants.size());
  int64_t cache = programs.prefill.cache_bytes, dram = programs.prefill.program.dram_bytes;
  std::printf("  DRAM: %lld B of constants, %lld B of cache, %lld B of activations\n", ll(constants), ll(cache),
              ll(dram - constants - cache));
  std::printf("  cache = %d layers x 2 (K and V) x %d tokens x %d features\n\n", static_cast<int>(w.layers.size()), context, w.width);

  std::printf("== 3. The moving instructions ==\n");
  int shown = 0, moving = 0;
  for (const Instr& in : programs.decode.program.instrs) {
    if (in.dram_step == 0) continue;
    moving++;
    if (shown++ < 2) std::printf("  %s\n", to_string(in).c_str());
  }
  std::printf("  %d of %d instructions have a moving address\n\n", moving, static_cast<int>(programs.decode.program.instrs.size()));

  std::printf("== 4. Is it still the same model? ==\n");
  CachedGenerator writer(w, programs);
  TextGenerator slow(w, full.program);
  std::vector<int> ids(text.begin() + 5000, text.begin() + 5000 + context);
  int same = 0;
  std::vector<float> scores = writer.start({ids[0]});
  for (int t = 1; t <= context; t++) {
    same += scores == slow.next_scores({ids.begin(), ids.begin() + t});
    if (t < context) scores = writer.next(ids[t]);
  }
  std::printf("  %d of %d positions: scores are identical, bit for bit\n\n", same, context);

  std::printf("== 5. How much faster? ==\n");
  SimStats before = timing(full), after = timing(programs.decode);
  std::printf("  %-22s %10s %12s %14s\n", "per new character", "cycles", "MACs", "DRAM traffic");
  auto row = [&](const char* name, const SimStats& s) {
    std::printf("  %-22s %10lld %12lld %12lld B\n", name, ll(s.total_cycles), ll(s.macs), ll(s.dram_read_bytes + s.dram_write_bytes));
  };
  row("without cache", before);
  row("with cache", after);
  auto ratio = [](int64_t a, int64_t b) { return static_cast<double>(a) / static_cast<double>(b); };
  std::printf("  %-22s %9.1fx %11.1fx %13.1fx\n\n", "improvement", ratio(before.total_cycles, after.total_cycles),
              ratio(before.macs, after.macs),
              ratio(before.dram_read_bytes + before.dram_write_bytes, after.dram_read_bytes + after.dram_write_bytes));
  std::printf("%s", format_stats(after).c_str());
  std::printf("  reading all constants once takes %lld cycles\n\n", ll(constants / o.hw.dram_bytes_per_cycle));

  std::printf("== 6. The same text, faster ==\n");
  std::vector<int> prompt = characters.encode("ROMEO:\n");
  CachedGenerator fast(w, programs);
  std::vector<int> a = fast.generate(prompt, 57, Sampling()), b = slow.generate(prompt, 57, Sampling());
  std::printf("%s\n", characters.decode(a).c_str());
  std::printf("  identical to the text of chapter 19: %s\n", a == b ? "yes" : "no");
  std::printf("  prefill %lld cycles, then 57 characters in %lld cycles\n", ll(fast.prefill_cycles()), ll(fast.decode_cycles()));
  return a == b && same == context ? 0 : 1;
}
