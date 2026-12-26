// simulator.h - A software model of the TinyNPU: computes real results and counts cycles.
#pragma once

#include <cstdint>
#include <vector>

#include "ch06_simulator/isa.h"

namespace tnpu {

// When one instruction ran, for timelines and profiling.
struct TraceEvent {
  int instr = 0;  // index in the program
  int engine = 0;
  int64_t start = 0;
  int64_t end = 0;
};

struct SimStats {
  int64_t total_cycles = 0;
  int64_t busy_cycles[kNumEngines] = {0, 0, 0};
  int64_t dram_read_bytes = 0;
  int64_t dram_write_bytes = 0;
  int64_t macs = 0;
  std::vector<TraceEvent> trace;
};

// What the runtime needs from an accelerator. In chapter 30 there is a second one: the real circuit.
class Device {
 public:
  virtual ~Device() = default;
  virtual void write_dram(int64_t addr, const void* data, int64_t bytes) = 0;
  virtual void read_dram(int64_t addr, void* data, int64_t bytes) const = 0;
  virtual SimStats run(const std::vector<Instr>& program, int position) = 0;
};

class Simulator : public Device {
 public:
  Simulator(const HwConfig& hw, int64_t dram_bytes);

  // Host access to DRAM (what a driver would do over PCIe or shared memory).
  void write_dram(int64_t addr, const void* data, int64_t bytes) override;
  void read_dram(int64_t addr, void* data, int64_t bytes) const override;

  // Executes the program and returns timing. Instructions take effect in program order,
  // which equals the parallel hardware's behaviour as long as check_races() passes.
  // `position` is the value of the position register (chapter 20).
  SimStats run(const std::vector<Instr>& program, int position = 0) override;

 private:
  void execute(const Instr& in);
  void exec_dma(const Instr& in);
  void exec_conv(const Instr& in);
  void exec_vector(const Instr& in);

  HwConfig hw_;
  int position_ = 0;
  std::vector<int8_t> dram_;
  std::vector<int8_t> spm_;
};

// Timing only: no data is touched, addresses are not even looked at.
SimStats simulate_timing(const HwConfig& hw, const std::vector<Instr>& program);

// Proves that every pair of conflicting instructions is ordered by engine order and waits.
// Throws, naming the two instructions, if synchronization is missing.
void check_races(const std::vector<Instr>& program);

// For every instruction: how many instructions of each engine are guaranteed to be
// finished before it starts. (A "vector clock"; shared with the scheduler.)
struct VectorClock {
  int done[kNumEngines] = {0, 0, 0};
};
std::vector<VectorClock> compute_clocks(const std::vector<Instr>& program);

}  // namespace tnpu
