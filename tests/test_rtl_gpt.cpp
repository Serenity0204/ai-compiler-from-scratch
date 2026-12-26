// Transformers on the whole chip: random small GPTs, and the mini GPT.
#include "mini_test.h"
#include "random_gpt.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch30_chip/chip_device.h"
#include "common/demo_util.h"

using namespace tnpu;

static void test_random_gpts() {
  int fast = 0;
  for (int seed = 0; seed < 16; seed++) {
    std::mt19937 rng(static_cast<unsigned>(seed));
    auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
    int chunk = pick(1, 5), context = chunk * pick(1, 4);
    GptWeights w = random_gpt(rng, pick(2, 30), context, pick(1, 3), pick(1, 12), pick(1, 2));
    std::vector<int> text = random_ids(rng, w, 2 * context);
    CompileOptions o;
    o.fuse = pick(0, 1) == 1;
    o.double_buffer = pick(0, 1) == 1;
    o.memory = static_cast<MemStrategy>(pick(0, 2));
    o.sched = static_cast<SchedMode>(pick(0, 2));
    o.hw.measured = pick(0, 1) == 1;
    fast += o.hw.measured;
    CachedPrograms programs = compile_cached_gpt(w, context, chunk, text, o);
    CachedGenerator simulator(w, programs), chip(w, programs, make_chip);
    std::vector<int> ids = random_ids(rng, w, context);
    int prompt = pick(1, context);
    std::vector<int> start(ids.begin(), ids.begin() + prompt);
    std::string name = "seed " + std::to_string(seed);
    expect(simulator.start(start) == chip.start(start), name + ": the prompt");
    for (int t = prompt; t < context; t++) {
      size_t at = static_cast<size_t>(t);
      expect(simulator.next(ids[at]) == chip.next(ids[at]), name + ": token " + std::to_string(t));
    }
  }
  expect(fast > 0 && fast < 16, "both cost models");
}

// The prompt and a few tokens. Every score must be the same.
static void test_mini_gpt() {
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  std::mt19937 rng(1);
  std::vector<int> text = random_ids(rng, w, 2 * w.context);
  CachedPrograms programs = compile_cached_gpt(w, w.context, 16, text, CompileOptions());
  CachedGenerator simulator(w, programs), chip(w, programs, make_chip);
  std::vector<int> prompt(text.begin(), text.begin() + 20);
  expect(simulator.start(prompt) == chip.start(prompt), "the prompt");
  for (size_t t = 20; t < 24; t++) expect(simulator.next(text[t]) == chip.next(text[t]), "one more token");
}

// Chapter 31: the measured costs must be close to the circuit. On the chip the engines wait for each
// other's memory, so there it may take a little longer.
static void test_costs() {
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  std::mt19937 rng(1);
  CachedPrograms programs = compile_cached_gpt(w, w.context, 16, random_ids(rng, w, 2 * w.context), CompileOptions());
  const Program& p = programs.decode.program;
  Session chip({programs.prefill.program, p}, make_chip);
  chip.run(1, make_tensor(DType::F32, p.input_shape), 0);
  HwConfig hw;
  hw.measured = true;
  for (const TraceEvent& t : chip.stats().trace) {
    const Instr& in = p.instrs[static_cast<size_t>(t.instr)];
    if (engine_of(in.op) == DMA) continue;
    double ratio = static_cast<double>(t.end - t.start) / static_cast<double>(instr_cycles(hw, in));
    expect(ratio > 0.9 && ratio < 1.7, "ratio " + std::to_string(ratio) + ": " + to_string(in));
  }
  double whole = static_cast<double>(chip.stats().total_cycles) / static_cast<double>(simulate_timing(hw, p.instrs).total_cycles);
  std::printf("       circuit / formula: %.3f\n", whole);
  expect(whole > 0.95 && whole < 1.1, "the whole program");
}

int main() { return run_tests({{"random GPTs", test_random_gpts}, {"mini GPT", test_mini_gpt}, {"measured costs", test_costs}}); }
