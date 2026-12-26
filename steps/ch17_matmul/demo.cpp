// Chapter 17 demo: matrix products on the convolution engine, and a transpose that disappears.
#include <cstdio>

#include "common/demo_util.h"

using namespace tnpu;

// Two tokens with three features each, times a 3 -> 2 weight matrix, on the convolution engine.
static void matrix_product_on_the_mxu() {
  std::printf("== 1. A matrix product is a 1x1 convolution ==\n");
  std::vector<int8_t> x = {1, 2, 3, 4, 5, 6}, w = {1, 0, 1, 0, 1, 0};
  int32_t params[6] = {0, 2, 1, 0, 2, 1};  // per output: bias 0, multiplier 2 / 2^1 = 1
  HwConfig hw;
  Simulator npu(hw, 256);
  npu.write_dram(0, x.data(), 6);
  npu.write_dram(16, w.data(), 6);
  npu.write_dram(32, params, 24);

  auto dma = [](Opcode op, int dram, int spm, int bytes) {
    Instr i;
    i.op = op;
    i.dram = dram;
    i.src = i.dst = spm;
    i.rows = 1;
    i.row_bytes = i.dram_stride = bytes;
    return i;
  };
  Instr conv;
  conv.op = Opcode::Conv;
  conv.src2 = 16;
  conv.params = 32;
  conv.dst = 64;
  conv.in_h = conv.out_h = 2;  // tokens
  conv.in_w = conv.out_w = 1;
  conv.in_c = 3;               // input features
  conv.out_c = 2;              // output features
  std::vector<Instr> program = {dma(Opcode::DmaLoad, 0, 0, 6), dma(Opcode::DmaLoad, 16, 16, 6),
                                dma(Opcode::DmaLoad, 32, 32, 24), conv, dma(Opcode::DmaStore, 64, 64, 4)};
  npu.run(program);
  int8_t y[4];
  npu.read_dram(64, y, 4);
  std::printf("  %s\n", to_string(conv).c_str());
  std::printf("  token 0: %d %d\n  token 1: %d %d\n\n", y[0], y[1], y[2], y[3]);
}

int main() {
  matrix_product_on_the_mxu();

  std::printf("== 2. The graph, before and after optimization ==\n");
  Graph g = load_tgraph("models/lookup.tgraph");
  std::printf("%s", to_string(g).c_str());
  std::vector<std::string> log = optimize_graph(g);
  for (const std::string& line : log) std::printf("  %s\n", line.c_str());
  std::printf("%s", to_string(g).c_str());
  return 0;
}
