// Chapter 30 demo: the whole chip runs the MLP and the CNN.
#include <algorithm>
#include <cstdio>

#include "ch02_import/importer.h"
#include "ch12_runtime/runtime.h"
#include "ch14_compiler/compiler.h"
#include "ch27_mxu/instruction.h"
#include "ch30_chip/chip_device.h"
#include "common/demo_util.h"

using namespace tnpu;

static Program compile(const std::string& name) {
  return compile_model(load_tgraph("models/" + name + ".tgraph"), load_idx_images("models/data/calib-images.idx", 8), CompileOptions()).program;
}

static Instr load(int dram, int spm, int bytes) {
  Instr in;
  in.op = Opcode::DmaLoad;
  in.dram = dram, in.dst = spm;
  in.rows = 1, in.row_bytes = bytes;
  return in;
}

// A row of the timeline: '#' for the time in which the engine works.
static void print_timeline(const SimStats& s, int64_t from, int64_t to, int width) {
  for (int e = 0; e < kNumEngines; e++) {
    std::string row(static_cast<size_t>(width), '.');
    for (const TraceEvent& t : s.trace) {
      if (t.engine != e) continue;
      for (int64_t x = t.start; x < t.end; x++) {
        if (x >= from && x < to) row[static_cast<size_t>((x - from) * width / (to - from))] = '#';
      }
    }
    std::printf("  %s |%s|\n", engine_name(e), row.c_str());
  }
}

static void small_program() {
  std::printf("== 1. A program with 4 instructions: load a, load b, add, store ==\n");
  std::vector<Instr> program = {load(0, 0, 64), load(64, 64, 64), Instr(), Instr()};
  Instr& add = program[2];
  add.op = Opcode::VecAdd;
  add.in_h = add.in_w = add.out_h = add.out_w = 1, add.in_c = add.out_c = 64;
  add.src2 = 64, add.dst = 128;
  add.mult_a = add.mult_b = 1 << 30, add.shift = 30;
  add.wait[DMA] = 2;  // both loads
  Instr& store = program[3];
  store.op = Opcode::DmaStore;
  store.dram = 128, store.src = 128, store.rows = 1, store.row_bytes = 64;
  store.wait[VPU] = 1;  // the add

  ChipDevice chip(256);
  std::vector<int8_t> numbers(128);
  for (size_t i = 0; i < 128; i++) numbers[i] = static_cast<int8_t>(i < 64 ? i : 10);
  chip.write_dram(0, numbers.data(), 128);
  SimStats s = chip.run(program, 0);
  std::printf("  waits     start   end   instruction\n");
  for (const TraceEvent& t : s.trace) {
    const Instr& in = program[static_cast<size_t>(t.instr)];
    std::printf("  %d %d %d %9d %5d   %s\n", in.wait[0], in.wait[1], in.wait[2], static_cast<int>(t.start), static_cast<int>(t.end), to_string(in).c_str());
  }
  int8_t sum[64];
  chip.read_dram(128, sum, 64);
  std::printf("  the result: %d %d %d ... %d\n", sum[0], sum[1], sum[2], sum[63]);
  print_timeline(s, 0, s.total_cycles, 60);
}

static void run_model(const char* name) {
  Program p = compile(name);
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 20);
  std::vector<int> labels = load_idx_labels("models/data/test-labels.idx", 20);
  Session simulator(p), chip(p, make_chip);
  int different = 0, correct = 0;
  for (size_t i = 0; i < images.size(); i++) {
    Tensor expected = simulator.run(images[i]);
    Tensor y = chip.run(images[i]);
    for (size_t k = 0; k < chip.raw_output().i8.size(); k++) different += chip.raw_output().i8[k] != simulator.raw_output().i8[k];
    correct += std::max_element(y.f32.begin(), y.f32.end()) - y.f32.begin() == labels[i];
  }
  const SimStats &c = chip.stats(), &s = simulator.stats();
  std::printf("  %s: %zu instructions, %d of 20 images correct, %d bytes different from the simulator\n", name, p.instrs.size(), correct, different);
  std::printf("  %10s %12s %12s %7s\n", "", "simulator", "circuit", "ratio");
  auto row = [](const char* what, int64_t a, int64_t b) {
    if (a == 0) return;  // this model does not use it
    std::printf("  %10s %12d %12d %7.2f\n", what, static_cast<int>(a), static_cast<int>(b), static_cast<double>(b) / static_cast<double>(a));
  };
  row("cycles", s.total_cycles, c.total_cycles);
  for (int e = 0; e < kNumEngines; e++) row(engine_name(e), s.busy_cycles[e], c.busy_cycles[e]);
}

static void slow_dram() {
  std::printf("\n== 4. The CNN with other DRAMs ==\n  latency   cycles\n");
  Program p = compile("cnn");
  Tensor image = load_idx_images("models/data/test-images.idx", 1)[0];
  for (int latency : {1, 24, 100, 400}) {
    Session chip(p, [=](const HwConfig&, int64_t bytes) {
      DramConfig config;
      config.latency = latency;
      return std::make_unique<ChipDevice>(bytes, config);
    });
    chip.run(image);
    std::printf("  %7d %8d\n", latency, static_cast<int>(chip.stats().total_cycles));
  }
}

int main() {
  small_program();

  std::printf("\n== 2. An instruction is 64 bytes ==\n");
  Program cnn = compile("cnn");
  const Instr& conv = *std::find_if(cnn.instrs.begin(), cnn.instrs.end(), [](const Instr& in) { return in.op == Opcode::Conv; });
  PackedInstr words = pack(conv);
  std::printf("  %s\n", to_string(conv).c_str());
  for (size_t i = 0; i < words.size(); i++) std::printf("%s%08x", i % 8 == 0 ? "  " : " ", words[i]), std::printf("%s", i % 8 == 7 ? "\n" : "");
  std::printf("  the program of the CNN: %zu instructions = %zu bytes\n", cnn.instrs.size(), cnn.instrs.size() * sizeof words);

  std::printf("\n== 3. Two models, 20 images ==\n");
  run_model("mlp");
  run_model("cnn");
  Session chip(cnn, make_chip);
  chip.run(load_idx_images("models/data/test-images.idx", 1)[0]);
  std::printf("  the CNN on the circuit, all %d cycles:\n", static_cast<int>(chip.stats().total_cycles));
  print_timeline(chip.stats(), 0, chip.stats().total_cycles, 72);

  slow_dram();
  return 0;
}
