// The whole chip: compiled models must give the same bytes on the circuit and on the simulator.
#include <random>

#include "mini_test.h"
#include "random_graph.h"
#include "ch02_import/importer.h"
#include "ch04_passes/passes.h"
#include "ch05_quantize/quantize.h"
#include "ch12_runtime/runtime.h"
#include "ch14_compiler/compiler.h"
#include "ch30_chip/chip_device.h"

using namespace tnpu;

// A chip whose DRAM is slow and often not ready.
static DeviceFactory chip_with(int latency, int percent, unsigned seed) {
  return [=](const HwConfig&, int64_t dram_bytes) {
    DramConfig config;
    config.latency = latency;
    auto rng = std::make_shared<std::mt19937>(seed);
    config.stall = [=] { return static_cast<int>((*rng)() % 100) < percent; };
    return std::make_unique<ChipDevice>(dram_bytes, config);
  };
}

// The rules of the program: an engine works on one instruction at a time, and what an instruction
// waits for has really finished before it starts.
static void expect_order(const std::vector<Instr>& program, const SimStats& s) {
  std::vector<int64_t> ends[kNumEngines];
  expect(s.trace.size() == program.size(), "every instruction was measured");
  for (const TraceEvent& t : s.trace) {
    const Instr& in = program[static_cast<size_t>(t.instr)];
    expect(t.end > t.start, "an instruction takes time");
    if (!ends[t.engine].empty()) expect(t.start >= ends[t.engine].back(), "one after the other");
    for (int e = 0; e < kNumEngines; e++) {
      if (in.wait[e] > 0) expect(t.start >= ends[e].at(static_cast<size_t>(in.wait[e] - 1)), "did not wait: " + to_string(in));
    }
    ends[t.engine].push_back(t.end);
  }
}

static void expect_same(const Program& program, const std::vector<Tensor>& inputs, const DeviceFactory& make, const std::string& what) {
  Session simulator(program), chip(program, make);
  for (const Tensor& x : inputs) {
    simulator.run(x);
    chip.run(x);
    expect(chip.raw_output().i8 == simulator.raw_output().i8, what + ": the bytes are different");
    expect_order(program.instrs, chip.stats());
  }
}

static Program compile(const std::string& name) {
  Graph g = load_tgraph("models/" + name + ".tgraph");
  return compile_model(g, load_idx_images("models/data/calib-images.idx", 8), CompileOptions()).program;
}

static void test_images() {
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 3);
  for (const char* name : {"mlp", "cnn"}) expect_same(compile(name), images, make_chip, name);
}

static void test_slow_dram() {
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 1);
  Program p = compile("cnn");
  expect_same(p, images, chip_with(1, 0, 1), "a fast DRAM");
  expect_same(p, images, chip_with(100, 0, 1), "a slow DRAM");
  expect_same(p, images, chip_with(24, 40, 1), "a DRAM that is often not ready");
}

static void test_random_models() {
  int compiled = 0;
  for (int seed = 0; seed < 24; seed++) {
    RandomGraph r(seed);
    Graph g = r.make();
    std::vector<Tensor> samples = {r.random_tensor(g.values[g.inputs[0]].shape, 1)};
    optimize_graph(g);
    Graph q = quantize_graph(g, calibrate(g, samples));
    CompileOptions o;
    o.fuse = seed % 2 == 0;
    o.double_buffer = seed % 3 != 0;
    o.sched = static_cast<SchedMode>(seed % 3);
    o.memory = static_cast<MemStrategy>(seed / 3 % 3);
    try {
      expect_same(compile_int8_graph(q, o).program, samples, chip_with(24, seed % 4 * 10, static_cast<unsigned>(seed)), "seed " + std::to_string(seed));
      compiled++;
    } catch (const std::exception& e) {
      if (std::string(e.what()).find("does not fit") == std::string::npos) throw;
    }
  }
  expect(compiled > 18, "most random models must compile");
}

static void test_errors() {
  ChipDevice chip(4096);
  Instr in;
  in.op = Opcode::DmaLoad;
  in.rows = 1, in.row_bytes = 8, in.dram = 1 << 20;
  expect_error([&] { chip.run({in}, 0); }, "address that does not exist");
  in.dram = 0, in.dram_step = 8, in.dram_span = 64;
  ChipDevice good(4096);
  expect_error([&] { good.run({in}, 9); }, "position does not exist");
  HwConfig hw;
  hw.mxu_cols = 8;
  expect_error([&] { make_chip(hw, 4096); }, "other hardware");
}

// The position register moves the addresses in the DRAM.
static void test_position() {
  ChipDevice chip(4096);
  std::vector<uint8_t> data(4096);
  for (size_t i = 0; i < data.size(); i++) data[i] = static_cast<uint8_t>(i / 8);
  chip.write_dram(0, data.data(), 4096);
  Instr load, store;
  load.op = Opcode::DmaLoad, store.op = Opcode::DmaStore;
  load.rows = store.rows = 1, load.row_bytes = store.row_bytes = 24;
  load.dram_step = 24, load.dram_span = 240;
  store.dram = 2048, store.wait[DMA] = 1;
  for (int position : {0, 3, 10}) {
    chip.run({load, store}, position);
    uint8_t got[24];
    chip.read_dram(2048, got, 24);
    for (int i = 0; i < 24; i++) expect(got[i] == 3 * position + i / 8, "the row of this position");
  }
}

// An empty program, and a long one that keeps every queue full.
static void test_lengths() {
  ChipDevice chip(4096);
  expect(chip.run({}, 0).total_cycles < 10, "nothing to do");
  std::vector<Instr> program;
  for (int i = 0; i < 300; i++) {
    Instr in;
    in.op = i % 3 ? Opcode::VecRelu : Opcode::DmaLoad;
    in.rows = 1, in.row_bytes = 16;
    in.in_h = in.out_h = in.in_w = in.out_w = 1, in.in_c = in.out_c = 16;
    in.src = in.dst = 1024;
    program.push_back(in);
  }
  expect_order(program, chip.run(program, 0));
}

static void test_speed() {
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 1);
  Session chip(compile("cnn"), make_chip);
  chip.run(images[0]);
  int64_t cycles = chip.stats().total_cycles;
  std::printf("       cnn: %d cycles\n", static_cast<int>(cycles));
  expect(cycles < 60000, "the chip became slower");
}

int main() {
  return run_tests({
      {"mlp and cnn", test_images},
      {"slow DRAM", test_slow_dram},
      {"random models", test_random_models},
      {"errors", test_errors},
      {"position", test_position},
      {"short and long programs", test_lengths},
      {"speed", test_speed},
  });
}
