// Chapter 27 demo: the whole matrix unit executes Conv instructions.
#include <algorithm>
#include <cstdio>
#include <random>

#include "Vloop_nest.h"
#include "Vmxu.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/text_generator.h"
#include "ch27_mxu/engine_driver.h"
#include "common/demo_util.h"

using namespace tnpu;

static const int kSpm = 32 * 1024;

static void loops_by_hand() {
  std::printf("== 1. Two for-loops as a circuit ==\n");
  std::printf("  for (y = 0; y < 2; y++) for (x = 0; x < 3; x++) address = 100 + y * 28 + x * 4\n");
  Clocked<Vloop_nest> loops;  // it has three loops; the outermost one runs once
  uint64_t count = 3 | uint64_t{2} << 16 | uint64_t{1} << 32, stride = 4 | uint64_t{28} << 16;
  loops->count = count;
  loops->stride = stride;
  loops->base = 100;
  loops->step = 0;
  loops->start = 1;
  loops.tick();
  loops->start = 0;
  loops->step = 1;
  Wave w;
  for (int t = 0; t < 7; t++) {
    loops.settle();
    bool done = loops->done;
    w.add("address", done ? "" : std::to_string(loops->value));
    w.add("x ends", done ? "" : std::to_string(loops->last & 1));
    w.add("y ends", done ? "" : std::to_string(loops->last >> 1 & 1));
    w.add("done", done);
    loops.tick();
  }
  w.print();
}

static void put_params(std::vector<uint8_t>& spm, int at, int32_t bias, int32_t mult, int32_t shift) {
  int32_t p[3] = {bias, mult, shift};
  std::memcpy(&spm[static_cast<size_t>(at)], p, sizeof p);
}

static void convolution_by_hand(EngineDriver<Vmxu>& mxu) {
  std::printf("\n== 2. A 3x3 image and a 2x2 kernel, by hand ==\n");
  Instr in;
  in.op = Opcode::Conv;
  in.in_h = in.in_w = 3;
  in.out_h = in.out_w = in.kernel = 2;
  in.in_c = in.out_c = 1;
  in.src = 0, in.src2 = 16, in.params = 32, in.dst = 48;
  for (int i = 0; i < 9; i++) mxu.memory[static_cast<size_t>(i)] = static_cast<uint8_t>(i + 1);
  for (int i = 0; i < 4; i++) mxu.memory[static_cast<size_t>(16 + i)] = static_cast<uint8_t>(i + 1);
  put_params(mxu.memory, 32, 5, 1, 1);  // + 5, then divide by 2

  int total[4] = {0, 0, 0, 0};
  std::printf("  weight          pixel 0   pixel 1   pixel 2   pixel 3\n");
  for (int k = 0; k < 4; k++) {
    for (int p = 0; p < 4; p++) total[p] += (k + 1) * ((p / 2 + k / 2) * 3 + p % 2 + k % 2 + 1);
    std::printf("  (%d,%d) = %d  %12d %9d %9d %9d\n", k / 2, k % 2, k + 1, total[0], total[1], total[2], total[3]);
  }
  mxu.run(in);
  std::printf("  (total + 5) / 2 from the circuit:");
  for (int p = 0; p < 4; p++) {
    int out = static_cast<int8_t>(mxu.memory[static_cast<size_t>(48 + p)]);
    std::printf(" %d", out);
    check(out == (total[p] + 5 + 1) / 2, "wrong result");
  }
  std::printf("\n");
}

static void who_works_when(EngineDriver<Vmxu>& mxu, const Instr& in) {
  std::printf("\n== 3. One instruction of the CNN: who works when? ==\n");
  std::printf("  %s\n", to_string(in).c_str());
  int64_t cycles = mxu.run(in);
  const char* names[3] = {"weights", "inputs", "params + results"};
  for (size_t p = 0; p < 3; p++) {
    const PortUse& u = mxu.use[p];
    std::printf("  %-17s cycle %3d to %3d, %3d requests\n", names[p], static_cast<int>(u.first), static_cast<int>(u.last), static_cast<int>(u.count));
  }
  std::printf("  done after %d cycles, the formula of chapter 6 says %d\n", static_cast<int>(cycles), static_cast<int>(instr_cycles(HwConfig(), in)));
}

static void against_the_formula(EngineDriver<Vmxu>& mxu, const char* name, const std::vector<Instr>& program) {
  int64_t cycles = 0, formula = 0, n = 0;
  for (const Instr& in : program) {
    if (in.op != Opcode::Conv) continue;
    cycles += mxu.run(in);
    formula += instr_cycles(HwConfig(), in);
    n++;
  }
  std::printf("  %-9s %6d %9d %9d %8.2f\n", name, static_cast<int>(n), static_cast<int>(formula), static_cast<int>(cycles),
              static_cast<double>(cycles) / static_cast<double>(formula));
}

static void random_convolutions(EngineDriver<Vmxu>& mxu) {
  std::printf("\n== 5. Random convolutions, compared with the simulator ==\n");
  std::mt19937 rng(1);
  auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
  int n = 0, different = 0;
  while (n < 200) {
    Instr in;
    in.op = Opcode::Conv;
    in.kernel = pick(1, 3), in.stride = pick(1, 2);
    in.pad_top = pick(0, in.kernel - 1), in.pad_left = pick(0, in.kernel - 1);
    in.in_h = pick(3, 14), in.in_w = pick(3, 14);
    in.in_c = pick(1, 40), in.out_c = pick(1, 40);
    in.out_h = (in.in_h + in.pad_top + pick(0, in.kernel - 1) - in.kernel) / in.stride + 1;
    in.out_w = (in.in_w + in.pad_left + pick(0, in.kernel - 1) - in.kernel) / in.stride + 1;
    in.src2 = (in.in_h * in.in_w * in.in_c + 15) / 16 * 16;
    in.params = (in.src2 + in.kernel * in.kernel * in.in_c * in.out_c + 15) / 16 * 16;
    in.dst = (in.params + 12 * in.out_c + 15) / 16 * 16;
    if (in.dst + in.out_h * in.out_w * in.out_c > kSpm) continue;
    for (uint8_t& b : mxu.memory) b = static_cast<uint8_t>(rng());
    for (int c = 0; c < in.out_c; c++) put_params(mxu.memory, in.params + 12 * c, pick(-20000, 20000), pick(1 << 30, 2147483647), pick(38, 42));
    std::vector<uint8_t> expected = run_on_simulator(mxu.memory, in);
    int busy = pick(0, 3);  // how often the scratchpad makes a port wait
    mxu.run(in, [&](int) { return pick(0, 4) < busy; });
    for (size_t i = 0; i < expected.size(); i++) different += expected[i] != mxu.memory[i];
    n++;
  }
  std::printf("  %d instructions, %d bytes of the scratchpad are different\n", n, different);
  check(different == 0, "the matrix unit is wrong");
}

int main() {
  loops_by_hand();
  EngineDriver<Vmxu> mxu(3, kSpm);
  convolution_by_hand(mxu);

  auto compiled = [](const std::string& model) {
    return compile_model(load_tgraph("models/" + model + ".tgraph"), load_idx_images("models/data/calib-images.idx", 8), CompileOptions()).program.instrs;
  };
  std::vector<Instr> mlp = compiled("mlp"), cnn = compiled("cnn");
  who_works_when(mxu, *std::find_if(cnn.begin(), cnn.end(), [](const Instr& i) { return i.op == Opcode::Conv && i.in_c == 16; }));

  std::printf("\n== 4. All Conv instructions of three models ==\n  model      count   formula   circuit    ratio\n");
  against_the_formula(mxu, "cnn", cnn);
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  std::vector<int> text = Characters("models/mini_gpt.vocab").encode(read_text_file("models/mini_gpt.valid.txt"));
  text.resize(static_cast<size_t>(4 * w.context));
  against_the_formula(mxu, "mini GPT", compile_gpt(w, w.context, text, CompileOptions()).program.instrs);
  against_the_formula(mxu, "mlp", mlp);

  random_convolutions(mxu);
  return 0;
}
