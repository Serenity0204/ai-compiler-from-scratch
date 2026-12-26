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
  explicit Session(const Program& program) : Session(std::vector<Program>{program}) {}

  // Chapter 20: several programs that share one DRAM, and so the weights and the KV cache. The
  // first one brings the constants.
  explicit Session(const std::vector<Program>& programs);

  // Runs one inference: host steps -> accelerator -> host steps.
  Tensor run(const Tensor& input) { return run(0, input, 0); }

  // Runs one of several programs, when `position` tokens are already in the cache.
  Tensor run(int which, const Tensor& input, int position);

  // Timing of the last run().
  const SimStats& stats() const { return stats_; }
  const Program& program() const { return programs_[0]; }

  // The raw int8 result of the last run(), before Dequantize (for bit-exact tests).
  const Tensor& raw_output() const { return raw_output_; }

 private:
  std::vector<Program> programs_;
  Simulator device_;
  SimStats stats_;
  Tensor raw_output_;
};

// Cycles spent per engine, utilization, DRAM traffic.
std::string format_stats(const SimStats& s);

}  // namespace tnpu
