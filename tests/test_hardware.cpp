// Instruction set, cycle model, race detector (chapter 6).
#include "mini_test.h"
#include "ch06_simulator/simulator.h"

using namespace tnpu;

static Instr dma(Opcode op, int dram, int spm, int bytes) {
  Instr i;
  i.op = op;
  i.dram = dram;
  (op == Opcode::DmaLoad ? i.dst : i.src) = spm;
  i.rows = 1;
  i.row_bytes = i.dram_stride = bytes;
  return i;
}

static Instr relu(int src, int dst, int n) {
  Instr i;
  i.op = Opcode::VecRelu;
  i.src = src;
  i.dst = dst;
  i.in_h = i.in_w = i.out_h = i.out_w = 1;
  i.in_c = i.out_c = n;
  return i;
}

static void test_cycle_model() {
  HwConfig hw;
  expect(instr_cycles(hw, dma(Opcode::DmaLoad, 0, 0, 100)) == 32 + 13, "100 bytes: 13 beats");
  Instr s = dma(Opcode::DmaLoad, 0, 0, 4);
  s.rows = 10;
  s.dram_stride = 64;
  expect(instr_cycles(hw, s) == 32 + 10, "10 separate pieces of 4 bytes: one beat each");
  Instr c;
  c.op = Opcode::Conv;
  c.out_h = c.out_w = 2;
  c.kernel = 3;
  c.in_c = 17;
  c.out_c = 16;
  expect(instr_cycles(hw, c) == 32 + 2 * 2 * 9 * 2 * 1, "17 input channels need two passes");
}

static void test_program_runs() {
  HwConfig hw;
  Simulator sim(hw, 256);
  std::vector<int8_t> data = {-5, 3, -128, 127};
  sim.write_dram(0, data.data(), 4);
  std::vector<Instr> p = {dma(Opcode::DmaLoad, 0, 0, 4), relu(0, 16, 4), dma(Opcode::DmaStore, 128, 16, 4)};
  p[1].wait[DMA] = 1;
  p[2].wait[VPU] = 1;
  check_races(p);
  SimStats s = sim.run(p);
  std::vector<int8_t> out(4);
  sim.read_dram(128, out.data(), 4);
  expect(out == std::vector<int8_t>{0, 3, 0, 127}, "relu result");
  expect(s.total_cycles == (32 + 1) + (8 + 1) + (32 + 1), "fully sequential");
}

static void test_parallel_engines() {
  HwConfig hw;
  std::vector<Instr> p = {dma(Opcode::DmaLoad, 0, 0, 800), relu(1024, 2048, 160)};
  expect(simulate_timing(hw, p).total_cycles == 132, "independent work overlaps");
}

static void test_race_detector() {
  std::vector<Instr> p = {dma(Opcode::DmaLoad, 0, 0, 4), relu(0, 16, 4)};
  expect_error([&] { check_races(p); }, "data race");
  p[1].wait[DMA] = 1;
  check_races(p);
  p[0].wait[VPU] = 1;
  expect_error([&] { check_races(p); }, "deadlock");
  expect_error([&] { simulate_timing(HwConfig(), p); }, "deadlock");
}

static void test_transitive_ordering() {
  // load -> relu -> store: a second relu that waits for the store is also after the load.
  std::vector<Instr> p = {dma(Opcode::DmaLoad, 0, 0, 4), relu(0, 16, 4), dma(Opcode::DmaStore, 64, 16, 4),
                          relu(0, 16, 4)};
  p[1].wait[DMA] = 1;
  p[2].wait[VPU] = 1;
  expect_error([&] { check_races(p); }, "data race");  // relu 3 overwrites what the store reads
  p[3].wait[DMA] = 2;
  check_races(p);
}

static void test_bounds() {
  Simulator sim(HwConfig(), 64);
  expect_error([&] { sim.run({dma(Opcode::DmaLoad, 60, 0, 8)}); }, "out of range");
  expect_error([&] { sim.run({dma(Opcode::DmaLoad, 0, 32 * 1024 - 4, 8)}); }, "out of range");
}

int main() {
  return run_tests({{"cycle model", test_cycle_model},
                    {"load, compute, store", test_program_runs},
                    {"independent engines overlap", test_parallel_engines},
                    {"race detector", test_race_detector},
                    {"transitive ordering", test_transitive_ordering},
                    {"out-of-range accesses are rejected", test_bounds}});
}
