// instruction.h - The instruction format of the chip: 16 words with 32 bits, 64 bytes together.
//
// Every field has a fixed place, so that the hardware finds it without any logic. The compiler's
// Instr (chapter 6) has the same fields, but as comfortable 32-bit integers.
#pragma once

#include <algorithm>
#include <array>
#include <string>

#include "ch01_graph/tensor.h"  // check()
#include "ch06_simulator/isa.h"

namespace tnpu {

using PackedInstr = std::array<uint32_t, 16>;

const int kStripPixels = 128;  // so many pixels fit into one half of the MXU's accumulator

// Puts one number into the word. Refuses numbers that do not fit, instead of cutting them off.
inline void put_field(PackedInstr& p, int word, int first_bit, int bits, int64_t value, const char* name) {
  bool fits = value >= -(int64_t{1} << (bits - 1)) && value < (int64_t{1} << bits);
  check(fits, std::string("the field ") + name + " does not fit into the instruction: " + std::to_string(value));
  uint32_t mask = bits == 32 ? ~0u : (1u << bits) - 1;
  p[static_cast<size_t>(word)] |= (static_cast<uint32_t>(value) & mask) << first_bit;
}

inline PackedInstr pack(const Instr& in) {
  PackedInstr p{};
  put_field(p, 0, 0, 8, static_cast<int>(in.op), "op");
  put_field(p, 0, 8, 8, in.per_channel, "per_channel");
  put_field(p, 0, 16, 8, in.kernel, "kernel");
  put_field(p, 0, 24, 8, in.stride, "stride");
  put_field(p, 1, 0, 16, in.wait[DMA], "wait[DMA]");
  put_field(p, 1, 16, 16, in.wait[MXU], "wait[MXU]");
  put_field(p, 2, 0, 16, in.wait[VPU], "wait[VPU]");
  put_field(p, 2, 16, 16, in.valid, "valid");
  put_field(p, 3, 0, 16, in.src, "src");
  put_field(p, 3, 16, 16, in.src2, "src2");
  put_field(p, 4, 0, 16, in.params, "params");
  put_field(p, 4, 16, 16, in.dst, "dst");
  put_field(p, 5, 0, 16, in.in_h, "in_h");
  put_field(p, 5, 16, 16, in.in_w, "in_w");
  put_field(p, 6, 0, 16, in.in_c, "in_c");
  put_field(p, 6, 16, 16, in.out_h, "out_h");
  put_field(p, 7, 0, 16, in.out_w, "out_w");
  put_field(p, 7, 16, 16, in.out_c, "out_c");
  put_field(p, 8, 0, 8, in.pad_top, "pad_top");
  put_field(p, 8, 8, 8, in.pad_left, "pad_left");
  put_field(p, 8, 16, 8, in.clamp_min, "clamp_min");
  put_field(p, 8, 24, 8, in.clamp_max, "clamp_max");
  put_field(p, 9, 0, 32, in.mult_a, "mult_a");
  put_field(p, 10, 0, 32, in.mult_b, "mult_b");
  put_field(p, 11, 0, 8, in.shift, "shift");
  if (engine_of(in.op) == DMA) {
    put_field(p, 11, 16, 16, in.dram_step, "dram_step");
    put_field(p, 12, 0, 32, in.dram, "dram");
    put_field(p, 13, 0, 32, in.dram_stride, "dram_stride");
    put_field(p, 14, 0, 16, in.rows, "rows");
    put_field(p, 14, 16, 16, in.row_bytes, "row_bytes");
  }
  check(in.op != Opcode::VecAvgPool || in.kernel <= 15, "the sum of such a large window does not fit into 16 bits");
  check(in.op != Opcode::VecLayerNorm || in.out_c <= 256, "the chip has no room for the constants of so many channels");
  check((in.op != Opcode::VecLayerNorm && in.op != Opcode::VecSoftmax) || in.out_w == 1, "a row must be one pixel");
  if (in.op == Opcode::Conv) {
    // The image is cut into strips of whole rows. The division is done here: the chip has no divider for it.
    check(in.out_w <= kStripPixels, "a row of the result is too wide for the accumulator");
    int rows = std::min(in.out_h, kStripPixels / in.out_w);
    put_field(p, 12, 0, 16, rows, "strip_rows");
    put_field(p, 12, 16, 16, (in.out_h + rows - 1) / rows, "strips");
  }
  return p;
}

}  // namespace tnpu
