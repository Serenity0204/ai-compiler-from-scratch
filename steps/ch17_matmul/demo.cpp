// Chapter 17 demo: matrix products on the convolution engine, and a transpose that disappears.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "ch05_quantize/quant_math.h"
#include "ch09_tiling/tiling.h"
#include "common/demo_util.h"

using namespace tnpu;

using Bytes = std::vector<int8_t>;

// Runs a * b^T on the accelerator. a is [rows, depth], b is [cols, depth], both int8, and every
// result is multiplied by `factor` before it is rounded. Returns [rows, cols].
static Bytes matmul_on_the_mxu(const Bytes& a, const Bytes& b, int depth, double factor, bool print = false) {
  int rows = static_cast<int>(a.size()) / depth, cols = static_cast<int>(b.size()) / depth;
  std::vector<int32_t> params;  // per column: bias, multiplier, shift
  int32_t mult = 0, shift = 0;
  to_fixed_point(factor, mult, shift);
  for (int c = 0; c < cols; c++) params.insert(params.end(), {0, mult, shift});

  HwConfig hw;
  Simulator npu(hw, 1024);
  npu.write_dram(0, a.data(), static_cast<int64_t>(a.size()));
  npu.write_dram(256, b.data(), static_cast<int64_t>(b.size()));
  npu.write_dram(512, params.data(), cols * 12);

  auto dma = [](Opcode op, int address, int bytes) {  // the same address in DRAM and scratchpad
    Instr i;
    i.op = op;
    i.dram = i.src = i.dst = address;
    i.rows = 1;
    i.row_bytes = i.dram_stride = bytes;
    return i;
  };
  Instr conv;
  conv.op = Opcode::Conv;
  conv.src = 0;       // a: "the picture"
  conv.src2 = 256;    // b: "the weights"
  conv.params = 512;
  conv.dst = 768;
  conv.in_h = conv.out_h = rows;  // tokens
  conv.in_w = conv.out_w = 1;
  conv.in_c = depth;  // input features
  conv.out_c = cols;  // output features
  npu.run({dma(Opcode::DmaLoad, 0, static_cast<int>(a.size())), dma(Opcode::DmaLoad, 256, static_cast<int>(b.size())),
           dma(Opcode::DmaLoad, 512, cols * 12), conv, dma(Opcode::DmaStore, 768, rows * cols)});
  Bytes result(static_cast<size_t>(rows * cols));
  npu.read_dram(768, result.data(), rows * cols);
  if (print) std::printf("  %s\n", to_string(conv).c_str());
  return result;
}

static void print_matrix(const Bytes& m, int cols, double scale = 0) {
  for (size_t i = 0; i < m.size(); i += cols) {
    std::printf("    [");
    for (int c = 0; c < cols; c++) std::printf(" %4d", m[i + c]);
    std::printf(" ]");
    if (scale > 0) {
      std::printf("  = [");
      for (int c = 0; c < cols; c++) std::printf(" %5.2f", m[i + c] * scale);
      std::printf(" ]");
    }
    std::printf("\n");
  }
}

static void scores_with_the_free_division() {
  // Q and K of chapter 16, stored as int8 with the scale 0.5: 2 becomes 4.
  const double kIn = 0.5, kOut = 0.05;
  Bytes q = {4, 0, 0, 4, 0, 4}, k = {4, 0, 0, 4, -4, 0};
  double plain = kIn * kIn / kOut, divided = plain / std::sqrt(2.0);
  std::printf("  multiplier without the division: 0.5 x 0.5 / 0.05         = %.3f\n", plain);
  print_matrix(matmul_on_the_mxu(q, k, 2, plain), 3, kOut);
  std::printf("  multiplier with / sqrt(2):       0.5 x 0.5 / 0.05 / 1.414 = %.3f\n", divided);
  print_matrix(matmul_on_the_mxu(q, k, 2, divided), 3, kOut);
  std::printf("  Same instruction, same number of cycles. Only one constant is different.\n\n");
}

static void transpose_for_free() {
  Bytes x = {1, 2, 3, 4, 5, 6}, w = {1, 0, 1, 0, 1, 0};
  std::printf("  MatMul(x, W) = V          one row per token\n");
  print_matrix(matmul_on_the_mxu(x, w, 3, 1.0), 2);
  std::printf("  MatMul(W, x) = V^T        one row per feature\n");
  print_matrix(matmul_on_the_mxu(w, x, 3, 1.0), 2);

  HwConfig hw;
  Instr copy;
  copy.op = Opcode::DmaLoad;
  copy.rows = 1;
  copy.row_bytes = copy.dram_stride = 32 * 32;
  Instr scattered = copy;  // the neighbour in the result is 32 bytes away: one byte at a time
  scattered.rows = 32 * 32;
  scattered.row_bytes = 1;
  scattered.dram_stride = 32;
  std::printf("  Moving a 32 x 32 matrix as it is: %4lld cycles. Transposing it: %lld cycles.\n\n",
              static_cast<long long>(instr_cycles(hw, copy)), static_cast<long long>(instr_cycles(hw, scattered)));
}

static void cut_a_sequence() {
  // 64 tokens, 128 features -> 512 features.
  Graph g;
  int x = g.add_input("x", {1, 64, 128});
  g.values[x].dtype = DType::I8;
  Attrs a;
  a.mult.assign(512, 1 << 30);
  a.shift.assign(512, 31);
  int w = g.add_constant("w", make_tensor(DType::I8, {512, 128}));
  g.outputs.push_back(g.add_node(OpKind::MatMul, "y", {x, w}, a));
  Group group;
  group.nodes = {0};
  HwConfig hw;
  std::printf("  x 64 x 128 = 8 KB, weights 512 x 128 = 64 KB, result 64 x 512 = 32 KB. Scratchpad: 32 KB\n");
  std::printf("  tokens per tile  features per tile  outer loop  tiles  weights loaded  cycles\n");
  auto row = [&](int h, int c, bool features_outer) {
    TilingPlan p = build_tiling(g, group, hw, h, c, features_outer, false);
    int64_t loaded = 0;
    for (const SpmBuffer& b : p.buffers) loaded += b.kind == BufferKind::Weight ? b.bytes : 0;
    std::printf("  %15d  %17d  %-10s  %5d  %11lld KB  %6lld%s\n", h, c, features_outer ? "features" : "tokens",
                static_cast<int>(p.tiles.size()), static_cast<long long>(loaded / 1024),
                static_cast<long long>(p.estimated_cycles), p.spm_bytes > hw.spm_bytes ? "  does not fit!" : "");
  };
  row(64, 512, true);
  row(64, 128, true);
  row(16, 128, true);
  row(16, 128, false);
  TilingPlan best;
  choose_tiling(g, group, hw, false, best);
  std::printf("  the compiler chooses:\n");
  row(best.tile_h, best.tile_c, best.channels_outer);
}

int main() {
  std::printf("== 1. A matrix product is a 1x1 convolution ==\n");
  print_matrix(matmul_on_the_mxu({1, 2, 3, 4, 5, 6}, {1, 0, 1, 0, 1, 0}, 3, 1.0, true), 2);
  std::printf("\n== 2. Attention scores: both sides are computed at run time ==\n");
  scores_with_the_free_division();
  std::printf("== 3. A transpose that costs nothing ==\n");
  transpose_for_free();

  std::printf("== 4. The compiler removes the Transpose ==\n");
  Graph g = load_tgraph("models/lookup.tgraph");
  std::printf("%s", to_string(g).c_str());
  std::vector<std::string> log = optimize_graph(g);
  for (const std::string& line : log) std::printf("  %s\n", line.c_str());
  std::printf("%s\n", to_string(g).c_str());

  std::printf("== 5. Cutting a sequence into tiles ==\n");
  cut_a_sequence();
  return 0;
}
