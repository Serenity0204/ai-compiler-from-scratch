// program.h - The compiler's final product: everything the runtime needs to run a model.
// This header is the whole contract between compiler and runtime.
#pragma once

#include <string>
#include <vector>

#include "ch06_simulator/isa.h"
#include "ch01_graph/tensor.h"

namespace tnpu {

// Work done by the host CPU before / after the accelerator program.
enum class HostOp { Transpose, Reshape, Quantize, Dequantize, Softmax };
const char* host_op_name(HostOp op);

struct HostStep {
  HostOp op = HostOp::Reshape;
  std::vector<int> perm;  // Transpose
  Shape shape;            // Reshape: the new shape
  float scale = 0.0f;     // Quantize / Dequantize
  std::vector<float> channel_scales;  // Quantize: one scale per feature, if not empty (chapter 22)
};

struct Program {
  std::string name;
  HwConfig hw;  // the hardware this program was compiled for

  // DRAM layout: [ constants | activations ]. Constants start at address 0.
  std::vector<int8_t> constants;
  int64_t dram_bytes = 0;

  Shape input_shape;           // what the user passes in, f32
  std::vector<HostStep> pre;   // ends with Quantize
  int64_t input_addr = 0;      // where the quantized input goes
  std::vector<Instr> instrs;   // the accelerator program
  int64_t output_addr = 0;     // where the int8 result appears
  Shape output_shape;          // its shape
  std::vector<HostStep> post;  // starts with Dequantize

  // Chapter 20: programs with a KV cache can start at the positions 0..max_position. A program that
  // only fills the cache has no output: output_shape is empty.
  int max_position = 0;
};

// The *.tnpu binary file format.
void save_program(const Program& p, const std::string& path);
Program load_program(const std::string& path);

// Full disassembly.
std::string to_string(const Program& p);

}  // namespace tnpu
