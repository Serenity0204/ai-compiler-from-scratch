// runtime.h - Loads a compiled program and runs it. Does not depend on the compiler.
#pragma once

#include <string>

#include "ch12_runtime/program.h"
#include "ch06_simulator/simulator.h"
#include "ch01_graph/tensor.h"

namespace tnpu {

class Session {
 public:
  // Loading is done once: allocate DRAM, copy the constants, check the program.
  explicit Session(const Program& program);

  // Runs one inference: host steps -> accelerator -> host steps.
  Tensor run(const Tensor& input);

  // Timing of the last run().
  const SimStats& stats() const { return stats_; }
  const Program& program() const { return program_; }

  // The raw int8 result of the last run(), before Dequantize (for bit-exact tests).
  const Tensor& raw_output() const { return raw_output_; }

 private:
  Program program_;
  Simulator device_;
  SimStats stats_;
  Tensor raw_output_;
};

// Cycles spent per engine, utilization, DRAM traffic.
std::string format_stats(const SimStats& s);

}  // namespace tnpu
