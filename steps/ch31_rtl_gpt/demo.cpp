// Chapter 31 demo: softmax, GELU and LayerNorm as circuits, and the chip writes text.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "Vdivide_root.h"
#include "Vnonlinear.h"
#include "Vnonlinear_1.h"
#include "Vnonlinear_16.h"
#include "Vnonlinear_2.h"
#include "Vnonlinear_8.h"
#include "ch05_quantize/quant_math.h"
#include "ch19_mini_gpt/characters.h"
#include "ch20_kv_cache/cached_gpt.h"
#include "ch27_mxu/engine_driver.h"
#include "ch30_chip/chip_device.h"
#include "common/demo_util.h"

using namespace tnpu;

static int cycles_of(int64_t v) { return static_cast<int>(v); }

static std::string binary(int v, int bits) {
  std::string s;
  for (int i = bits - 1; i >= 0; i--) s += v >> i & 1 ? '1' : '0';
  return s;
}

static void divide_by_hand() {
  std::printf("== 1. 29 / 5 on paper, in binary: 11101 / 101 ==\n  bring down   rest   fits?   rest after   result\n");
  int rest = 0, result = 0;
  for (int bit = 4; bit >= 0; bit--) {
    rest = rest * 2 + (29 >> bit & 1);
    bool fits = rest >= 5;
    std::printf("  %10d %6s %7s", 29 >> bit & 1, binary(rest, 4).c_str(), fits ? "yes" : "no");
    if (fits) rest -= 5;
    result = result * 2 + fits;
    std::printf(" %12s   %6s\n", binary(rest, 4).c_str(), binary(result, 5).c_str());
  }
  std::printf("  29 / 5 = %d, rest %d\n", result, rest);

  Clocked<Vdivide_root> unit;
  unit->start = 0;
  unit.reset();
  unit->norm = 0;
  unit->sum = 1576235;  // the row of chapter 18
  unit->start = 1;
  int cycles = 0;
  for (unit.settle(); !unit->done; unit.settle(), cycles++) unit.tick(), unit->start = 0;
  std::printf("  the circuit: 127 x 2^40 / 1576235 = %u, in %d cycles\n", unit->factor, cycles);
}

using Unit = EngineDriver<Vnonlinear>;

static void put(Unit& unit, int at, const std::vector<int32_t>& words) { std::memcpy(&unit.memory[static_cast<size_t>(at)], words.data(), words.size() * 4); }

static Instr nonlinear(Opcode op, int rows, int width) {
  Instr in;
  in.op = op;
  in.in_h = in.out_h = rows, in.in_w = in.out_w = 1, in.in_c = in.out_c = width;
  in.params = 0, in.src = 2048, in.dst = 8192, in.valid = 1;
  return in;
}

// The rows that chapter 18 calculated on paper.
static void rows_by_hand() {
  std::printf("\n== 2. The rows of chapter 18 ==\n");
  Unit unit(2, 32 * 1024);
  auto run = [&](const char* name, const Instr& in, const std::vector<int>& x) {
    std::printf("  %-10s [", name);
    for (size_t i = 0; i < x.size(); i++) unit.memory[2048 + i] = static_cast<uint8_t>(x[i]), std::printf("%s%d", i ? " " : "", x[i]);
    int64_t cycles = unit.run(in);
    std::printf("] -> [");
    for (size_t i = 0; i < x.size(); i++) std::printf("%s%d", i ? " " : "", static_cast<int8_t>(unit.memory[8192 + i]));
    std::printf("]   %d cycles\n", cycles_of(cycles));
  };
  put(unit, 0, make_exp_table(0.05f));
  Instr softmax = nonlinear(Opcode::VecSoftmax, 1, 4);
  softmax.valid = 3;  // the last one is masked
  run("softmax", softmax, {40, 60, 20, 90});
  put(unit, 0, make_layer_norm_table({1, 1, 1, 1}, {0, 0, 0, 0}, 1e-5f, {1}, {0.02f}));
  run("LayerNorm", nonlinear(Opcode::VecLayerNorm, 1, 4), {1, 3, 5, 7});
}

template <class Circuit>
static void lanes(int n) {
  EngineDriver<Circuit> unit(2, 32 * 1024);
  std::printf("  %5d", n);
  Instr todo[3] = {nonlinear(Opcode::VecLookup, 64, 32), nonlinear(Opcode::VecSoftmax, 7, 64), nonlinear(Opcode::VecLayerNorm, 3, 96)};
  for (const Instr& in : todo) {
    if (in.op == Opcode::VecLayerNorm && in.out_c > 64 * n) {
      std::printf(" %13s", "no room");
      continue;
    }
    std::vector<int32_t> table = in.op == Opcode::VecLayerNorm ? make_layer_norm_table(std::vector<float>(96, 1), std::vector<float>(96, 0), 1e-5f, {1}, {0.02f}) : make_exp_table(0.05f);
    std::memcpy(unit.memory.data(), table.data(), table.size() * 4);
    std::printf(" %13d", cycles_of(unit.run(in)));
  }
  std::printf("\n");
}

static void compare(const char* name, const Program& p, const SimStats& s) {
  struct Sum { int64_t n = 0, simple = 0, measured = 0, circuit = 0; } sums[10];
  HwConfig simple, measured;
  measured.measured = true;
  for (const TraceEvent& t : s.trace) {
    const Instr& in = p.instrs[static_cast<size_t>(t.instr)];
    Sum& sum = sums[static_cast<size_t>(in.op)];
    sum.n++, sum.simple += instr_cycles(simple, in), sum.measured += instr_cycles(measured, in), sum.circuit += t.end - t.start;
  }
  std::printf("  %s\n  %-10s %6s %15s %17s %9s\n", name, "", "count", "simple formula", "measured formula", "circuit");
  for (size_t op = 0; op < 10; op++) {
    if (sums[op].n == 0) continue;
    std::printf("  %-10s %6d %15d %17d %9d\n", opcode_name(static_cast<Opcode>(op)), cycles_of(sums[op].n), cycles_of(sums[op].simple), cycles_of(sums[op].measured), cycles_of(sums[op].circuit));
  }
  std::printf("  %-10s %6s %15d %17d %9d\n", "program", "", cycles_of(simulate_timing(simple, p.instrs).total_cycles),
              cycles_of(simulate_timing(measured, p.instrs).total_cycles), cycles_of(s.total_cycles));
}

int main() {
  divide_by_hand();
  rows_by_hand();

  std::printf("\n== 3. How many lanes? Cycles for one instruction ==\n  lanes  lookup 64x32  softmax 7x64     norm 3x96\n");
  lanes<Vnonlinear_1>(1);
  lanes<Vnonlinear_2>(2);
  lanes<Vnonlinear>(4);
  lanes<Vnonlinear_8>(8);
  lanes<Vnonlinear_16>(16);

  std::printf("\n== 4. The chip writes ==\n");
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  Characters characters("models/mini_gpt.vocab");
  std::vector<int> text = characters.encode(read_text_file("models/mini_gpt.valid.txt"));
  text.resize(static_cast<size_t>(16 * w.context));
  CachedPrograms programs = compile_cached_gpt(w, w.context, 16, text, CompileOptions());
  CachedGenerator simulator(w, programs), chip(w, programs, make_chip);
  std::vector<int> prompt = characters.encode("ROMEO:\n");
  std::vector<int> a = simulator.generate(prompt, 57, Sampling()), b = chip.generate(prompt, 57, Sampling());
  std::printf("%s\n  identical to the text of the simulator: %s\n", characters.decode(b).c_str(), a == b ? "yes" : "no");
  std::printf("  cycles per character: simulator %d, circuit %d\n", cycles_of(simulator.decode_cycles() / 57), cycles_of(chip.decode_cycles() / 57));
  check(a == b, "the chip writes something else");

  std::printf("\n== 5. Where are the formulas wrong? ==\n");
  std::vector<Program> both = {programs.prefill.program, programs.decode.program};
  Session session(both, make_chip);
  session.run(1, make_tensor(DType::F32, both[1].input_shape), 0);
  compare("mini GPT, one character", both[1], session.stats());

  std::printf("\n== 6. The compiler learns: the same models, compiled with the measured costs ==\n");
  std::printf("  %-18s %12s %15s\n", "", "simple costs", "measured costs");
  Tensor image = load_idx_images("models/data/test-images.idx", 1)[0];
  int cycles[3][2];
  for (int measured = 0; measured < 2; measured++) {
    CompileOptions o;
    o.hw.measured = measured != 0;
    Session cnn(compile_model(load_tgraph("models/cnn.tgraph"), load_idx_images("models/data/calib-images.idx", 8), o).program, make_chip);
    cnn.run(image);
    cycles[0][measured] = cycles_of(cnn.stats().total_cycles);
    CachedPrograms p = compile_cached_gpt(w, w.context, 16, text, o);
    Session gpt({p.prefill.program, p.decode.program}, make_chip);
    gpt.run(0, make_tensor(DType::F32, p.prefill.program.input_shape), 0);
    cycles[1][measured] = cycles_of(gpt.stats().total_cycles);
    gpt.run(1, make_tensor(DType::F32, p.decode.program.input_shape), 0);
    cycles[2][measured] = cycles_of(gpt.stats().total_cycles);
  }
  const char* names[] = {"cnn", "mini GPT, prefill", "mini GPT, decode"};
  for (int i = 0; i < 3; i++) {
    std::printf("  %-18s %12d %15d  %+.1f%%\n", names[i], cycles[i][0], cycles[i][1], 100.0 * (cycles[i][1] - cycles[i][0]) / cycles[i][0]);
  }
  return 0;
}
