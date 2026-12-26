// Chapter 29 demo: the vector unit adds, clamps and pools 16 numbers per cycle.
#include <algorithm>
#include <cstdio>
#include <random>

#include "Vvpu.h"
#include "Vvpu_lane.h"
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch19_mini_gpt/text_generator.h"
#include "ch27_mxu/engine_driver.h"
#include "common/demo_util.h"

using namespace tnpu;

static const int kSpm = 32 * 1024;
using Driver = EngineDriver<Vvpu>;

static int in_lane(Clocked<Vvpu_lane>& lane, int a, int b, int mult_a, int mult_b, int shift, int lo) {
  lane->move = 1;
  lane->a = static_cast<uint16_t>(a);
  lane->b = static_cast<uint8_t>(b);
  lane->mult_a = static_cast<uint32_t>(mult_a);
  lane->mult_b = static_cast<uint32_t>(mult_b);
  lane->shift = static_cast<uint8_t>(shift);
  lane->lo = static_cast<uint8_t>(lo);
  lane->hi = 127;
  for (int i = 0; i < 3; i++) lane.tick();
  return static_cast<int8_t>(lane->out);
}

static void lanes_by_hand() {
  std::printf("== 1. One lane: (a * mult_a + b * mult_b) / 2^shift, rounded and clamped ==\n");
  Clocked<Vvpu_lane> lane;
  std::printf("  add:  (20 * 3 + -6 * 5) / 8 = 30 / 8 = 3.75   -> %d\n", in_lane(lane, 20, -6, 3, 5, 3, -128));
  std::printf("  add:  (100 * 6 + 90 * 6) / 8 = 142.5          -> %d\n", in_lane(lane, 100, 90, 6, 6, 3, -128));
  std::printf("  relu: a * 2 / 2, at least 0:");
  for (int a : {-128, -5, 0, 7, 127}) std::printf("  %d -> %d", a, in_lane(lane, a, 0, 2, 0, 1, 0));
  std::printf("\n");
}

static void pooling_by_hand(Driver& vpu) {
  std::printf("\n== 2. Pooling a 4x4 image with 2x2 windows ==\n");
  const int image[16] = {1, 5, 2, 0, 3, 7, 4, 2, 0, 1, 9, 8, 2, 1, 7, 6};
  for (int i = 0; i < 16; i++) vpu.memory[static_cast<size_t>(i)] = static_cast<uint8_t>(image[i]);
  for (int y = 0; y < 4; y++) {
    std::printf("   ");
    for (int x = 0; x < 4; x++) std::printf(" %d", image[y * 4 + x]);
    std::printf("\n");
  }
  Instr in;
  in.in_h = in.in_w = 4;
  in.out_h = in.out_w = in.kernel = in.stride = 2;
  in.in_c = in.out_c = 1;
  in.dst = 64;
  in.mult_a = 1;  // sum * 1 / 2^2: the average of four numbers
  in.shift = 2;
  for (Opcode op : {Opcode::VecMaxPool, Opcode::VecAvgPool}) {
    in.op = op;
    vpu.run(in);
    std::printf("  %s", op == Opcode::VecMaxPool ? "maximum:" : "average:");
    for (size_t i = 0; i < 4; i++) std::printf(" %d", static_cast<int8_t>(vpu.memory[64 + i]));
    std::printf("\n");
  }
}

static void constants_per_channel(Driver& vpu) {
  std::printf("\n== 3. Add 8 pixels with 128 channels ==\n");
  Instr in;
  in.op = Opcode::VecAdd;
  in.in_h = in.out_h = 8;
  in.in_w = in.out_w = 1;
  in.in_c = in.out_c = 128;
  in.src2 = 1024, in.dst = 2048, in.params = 3072;
  in.mult_a = in.mult_b = 1 << 30;
  in.shift = 31;
  std::fill(vpu.memory.begin(), vpu.memory.end(), uint8_t{1});
  std::printf("  the same constants for all channels:  %3d cycles\n", static_cast<int>(vpu.run(in)));
  in.per_channel = 1;
  std::printf("  other constants for every channel:    %3d cycles\n", static_cast<int>(vpu.run(in)));
  std::printf("  the formula of chapter 6:             %3d cycles\n", static_cast<int>(instr_cycles(HwConfig(), in)));
}

static void against_the_formula(Driver& vpu, const char* name, const std::vector<Instr>& program) {
  int64_t cycles[4] = {0, 0, 0, 0}, formula[4] = {0, 0, 0, 0};
  int n[4] = {0, 0, 0, 0};
  for (const Instr& in : program) {
    if (in.op < Opcode::VecAdd || in.op > Opcode::VecAvgPool) continue;
    size_t kind = static_cast<size_t>(in.op) - static_cast<size_t>(Opcode::VecAdd);
    cycles[kind] += vpu.run(in);
    formula[kind] += instr_cycles(HwConfig(), in);
    n[kind]++;
  }
  for (size_t k = 0; k < 4; k++) {
    if (n[k] == 0) continue;
    std::printf("  %-9s %-8s %5d %9d %9d %8.2f\n", name, opcode_name(static_cast<Opcode>(k + static_cast<size_t>(Opcode::VecAdd))), n[k],
                static_cast<int>(formula[k]), static_cast<int>(cycles[k]), static_cast<double>(cycles[k]) / static_cast<double>(formula[k]));
  }
}

static void random_instructions(Driver& vpu) {
  std::printf("\n== 5. Random instructions, compared with the simulator ==\n");
  std::mt19937 rng(1);
  auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
  int different = 0;
  const int n = 400;
  for (int k = 0; k < n; k++) {
    Instr in;
    in.op = static_cast<Opcode>(pick(static_cast<int>(Opcode::VecAdd), static_cast<int>(Opcode::VecAvgPool)));
    bool pool = in.op == Opcode::VecMaxPool || in.op == Opcode::VecAvgPool;
    in.in_h = in.out_h = pick(3, 12), in.in_w = in.out_w = pick(3, 12), in.in_c = in.out_c = pick(1, 40);
    if (pool) {
      in.kernel = 3, in.stride = pick(1, 2), in.pad_top = in.pad_left = 1;
      in.out_h = (in.in_h - 1) / in.stride + 1, in.out_w = (in.in_w - 1) / in.stride + 1;
    }
    in.per_channel = in.op == Opcode::VecAdd && pick(0, 1);
    in.src2 = 6000, in.params = 12000, in.dst = 13000;
    in.mult_a = pick(1 << 26, 1 << 30), in.mult_b = pick(1 << 26, 1 << 30), in.shift = 30;
    for (uint8_t& b : vpu.memory) b = static_cast<uint8_t>(rng());
    for (size_t c = 0; c < 40; c++) vpu.memory[static_cast<size_t>(in.params) + c * 12 + 8] = static_cast<uint8_t>(pick(28, 34));
    for (size_t c = 0; c < 40; c++) std::fill_n(&vpu.memory[static_cast<size_t>(in.params) + c * 12 + 9], 3, uint8_t{0});
    std::vector<uint8_t> expected = run_on_simulator(vpu.memory, in);
    int busy = pick(0, 6);
    vpu.run(in, [&](int) { return pick(0, 9) < busy; });
    for (size_t i = 0; i < expected.size(); i++) different += expected[i] != vpu.memory[i];
  }
  std::printf("  %d instructions, %d bytes of the scratchpad are different\n", n, different);
  check(different == 0, "the vector unit is wrong");
}

int main() {
  lanes_by_hand();
  Driver vpu(3, kSpm);
  pooling_by_hand(vpu);
  constants_per_channel(vpu);

  std::printf("\n== 4. All instructions of two models ==\n  model     op       count   formula   circuit    ratio\n");
  Graph g = load_tgraph("models/cnn.tgraph");
  against_the_formula(vpu, "cnn", compile_model(g, load_idx_images("models/data/calib-images.idx", 8), CompileOptions()).program.instrs);
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  std::vector<int> text = Characters("models/mini_gpt.vocab").encode(read_text_file("models/mini_gpt.valid.txt"));
  text.resize(static_cast<size_t>(4 * w.context));
  against_the_formula(vpu, "mini GPT", compile_gpt(w, w.context, text, CompileOptions()).program.instrs);

  random_instructions(vpu);
  return 0;
}
