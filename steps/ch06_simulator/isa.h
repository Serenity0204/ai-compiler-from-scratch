// isa.h - Hardware description, instruction set and cycle model of the TinyNPU accelerator.
//
//            +-------------------------- TinyNPU ---------------------------+
//   DRAM <-->| DMA <--> Scratchpad (SPM) <--> MXU (16x16 int8 MAC array)     |
//            |                           <--> VPU (16 lanes: add/relu/pool)  |
//            +---------------------------------------------------------------+
//
// The three engines run in parallel. Each one executes its own instructions in order.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tnpu {

struct HwConfig {
  int spm_bytes = 32 * 1024;   // on-chip scratchpad size
  int mxu_rows = 16;           // input channels consumed per cycle
  int mxu_cols = 16;           // output channels produced per cycle
  int vpu_lanes = 16;          // int8 elements per cycle
  int dram_bytes_per_cycle = 8;
  int dma_startup = 32;        // fixed cost of every DMA transfer
  int mxu_startup = 32;        // filling and draining the systolic array
  int vpu_startup = 8;
  bool measured = false;       // use the costs that were measured on the circuit, see chapter 31
};

enum Engine { DMA = 0, MXU = 1, VPU = 2 };
const int kNumEngines = 3;
const char* engine_name(int engine);

enum class Opcode {
  DmaLoad,     // DRAM -> SPM
  DmaStore,    // SPM -> DRAM
  Conv,        // MXU: convolution (a fully connected layer is a 1x1 convolution)
  VecAdd,      // VPU: clamp((a * mult_a + b * mult_b) >> shift)
  VecRelu,     // VPU: max(a, 0)
  VecMaxPool,  // VPU
  VecAvgPool,  // VPU
  // Added in chapter 18, all on the VPU:
  VecSoftmax,   // softmax of every row
  VecLookup,    // out = table[in], for any function of one int8 number
  VecLayerNorm  // every row gets mean 0 and variance 1, then x gain + shift
};
const char* opcode_name(Opcode op);
Engine engine_of(Opcode op);

// One fixed-size instruction. Fields that an opcode does not use stay 0.
// Every field is an int32, so encoding a program to a file is trivial.
struct Instr {
  Opcode op = Opcode::DmaLoad;

  // Synchronization: do not start before engine e has finished its first wait[e] instructions.
  int32_t wait[kNumEngines] = {0, 0, 0};

  // Addresses in bytes. DMA uses dram + (src or dst); the other engines only see the SPM.
  int32_t dram = 0;
  int32_t src = 0;     // first input
  int32_t src2 = 0;    // Conv: weights [oc, k, k, ic]; VecAdd: second operand
  int32_t params = 0;  // Conv: per output channel {bias, mult, shift}, 3 x int32; for the
                       // instructions of chapter 18: their table
  int32_t dst = 0;

  // DMA: copies `rows` pieces of `row_bytes`. Pieces are packed in the SPM and
  // `dram_stride` bytes apart in DRAM.
  int32_t rows = 0;
  int32_t row_bytes = 0;
  int32_t dram_stride = 0;
  // Chapter 20: the chip has a register `position`, set before every run. The DRAM address moves
  // by position * dram_step, but never by more than dram_span.
  int32_t dram_step = 0;
  int32_t dram_span = 0;

  // Compute: tile shapes, always height x width x channels.
  int32_t in_h = 0, in_w = 0, in_c = 0;
  int32_t out_h = 0, out_w = 0, out_c = 0;
  int32_t kernel = 1, stride = 1;
  int32_t pad_top = 0, pad_left = 0;  // bottom/right padding is implied by the shapes

  // Output stage.
  int32_t clamp_min = -128, clamp_max = 127;  // clamp_min = 0 is a free Relu
  int32_t mult_a = 0, mult_b = 0, shift = 0;  // VecAdd, VecAvgPool (mult_a only)
  // Chapter 22, VecAdd: 1 = take {mult_a, mult_b, shift} of every channel from the table at `params`.
  int32_t per_channel = 0;

  // VecSoftmax: the first row uses `valid` inputs (+ position), and each following row one more.
  int32_t valid = 0;

  // Debug information, ignored by the hardware: which group the instruction came from.
  int32_t tag = 0;
};

// Cost of one instruction, not counting the time it waits.
int64_t instr_cycles(const HwConfig& hw, const Instr& in);

// Disassembly, e.g. "MXU  conv      [spm 0x0000] 10x28x16 -> ..."
std::string to_string(const Instr& in);

// Memory touched by an instruction, used for dependency analysis and race detection.
struct MemRange {
  bool in_spm = true;  // false: DRAM
  bool is_write = false;
  int64_t begin = 0;
  int64_t end = 0;  // one past the last byte
};
std::vector<MemRange> memory_accesses(const Instr& in);

// True if two instructions touch the same memory and at least one of them writes it.
bool conflicts(const std::vector<MemRange>& a, const std::vector<MemRange>& b);

}  // namespace tnpu
