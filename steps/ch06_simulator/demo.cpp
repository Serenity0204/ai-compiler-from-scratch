// Chapter 6 demo: program the accelerator by hand, without any compiler.
#include <cstdio>
#include <cstring>
#include <exception>

#include "ch06_simulator/simulator.h"

using namespace tnpu;

static Instr dma(Opcode op, int dram, int spm, int bytes) {
  Instr i;
  i.op = op;
  i.dram = dram;
  if (op == Opcode::DmaLoad) i.dst = spm; else i.src = spm;
  i.rows = 1;
  i.row_bytes = i.dram_stride = bytes;
  return i;
}

int main() {
  // A 3x3 image, one 2x2 kernel, bias 10: the example from chapter 3, now in int8.
  int8_t image[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  int8_t kernel[4] = {1, 0, 0, 1};
  int32_t params[3] = {10, 1 << 30, 30};  // bias, mult, shift: a multiplier of exactly 1.0

  HwConfig hw;
  Simulator npu(hw, 1024);
  npu.write_dram(0, image, 9);
  npu.write_dram(16, kernel, 4);
  npu.write_dram(32, params, 12);

  Instr conv;
  conv.op = Opcode::Conv;
  conv.src = 0;
  conv.src2 = 16;
  conv.params = 32;
  conv.dst = 64;
  conv.in_h = conv.in_w = 3;
  conv.in_c = 1;
  conv.out_h = conv.out_w = 2;
  conv.out_c = 1;
  conv.kernel = 2;

  std::vector<Instr> program = {dma(Opcode::DmaLoad, 0, 0, 9), dma(Opcode::DmaLoad, 16, 16, 4),
                                dma(Opcode::DmaLoad, 32, 32, 12), conv, dma(Opcode::DmaStore, 128, 64, 4)};

  std::printf("== 1. Forgetting to synchronize ==\n");
  try {
    check_races(program);
  } catch (const std::exception& e) {
    std::printf("%s\n", e.what());
  }

  std::printf("\n== 2. With synchronization ==\n");
  program[3].wait[DMA] = 3;  // the convolution needs all three loads
  program[4].wait[MXU] = 1;  // the store needs the convolution
  check_races(program);
  SimStats stats = npu.run(program);
  for (const TraceEvent& t : stats.trace) {
    std::printf("cycle %3d - %3d  %s\n", static_cast<int>(t.start), static_cast<int>(t.end),
                to_string(program[t.instr]).c_str());
  }
  int8_t result[4];
  npu.read_dram(128, result, 4);
  std::printf("result: %d %d %d %d\n", result[0], result[1], result[2], result[3]);

  std::printf("\n== 3. What does a big layer cost? ==\n");
  Instr load = dma(Opcode::DmaLoad, 0, 0, 784 * 128);
  Instr fc;
  fc.op = Opcode::Conv;
  fc.in_h = fc.in_w = fc.out_h = fc.out_w = 1;
  fc.in_c = 784;
  fc.out_c = 128;
  std::printf("784 -> 128 fully connected: load weights %d cycles, compute %d cycles\n",
              static_cast<int>(instr_cycles(hw, load)), static_cast<int>(instr_cycles(hw, fc)));
  Instr c3 = fc;
  c3.out_h = c3.out_w = 28;
  c3.in_c = c3.out_c = 16;
  c3.kernel = 3;
  std::printf("28x28 conv 16 -> 16:        load weights %d cycles, compute %d cycles\n",
              static_cast<int>(instr_cycles(hw, dma(Opcode::DmaLoad, 0, 0, 16 * 16 * 9))),
              static_cast<int>(instr_cycles(hw, c3)));
  return 0;
}
