// clocked.h - Drives a circuit that Verilator translated to C++.
#pragma once

#include <verilated.h>
#include <verilated_vcd_c.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace tnpu {

// One circuit and its clock. The order of work in every cycle:
//   1. write the inputs     2. settle(), then read outputs     3. tick()
template <class Circuit>
class Clocked {
 public:
  Clocked() {
    context_.randReset(2);  // like in a real chip, registers start with garbage until they are reset
    top_ = std::make_unique<Circuit>(&context_);
  }
  ~Clocked() {
    if (trace_) trace_->close();
    Verilated::threadContextp(&context_);  // the clean-up asks for it, and another circuit may have been last
    top_->final();
  }

  Circuit* operator->() { return top_.get(); }

  // Lets the wires take their values. No register changes.
  void settle() {
    top_->clk = 0;
    top_->eval();
  }

  // One rising edge of the clock: all registers take their new values together.
  void tick() {
    settle();
    if (trace_) trace_->dump(static_cast<uint64_t>(cycle_ * 10));
    top_->clk = 1;
    top_->eval();
    if (trace_) trace_->dump(static_cast<uint64_t>(cycle_ * 10 + 5));
    cycle_++;
  }

  void reset() {
    top_->rst = 1;
    tick();
    top_->rst = 0;
    cycle_ = 0;
  }

  int64_t cycle() const { return cycle_; }

  // Records every signal in a file that a waveform viewer such as GTKWave can show.
  void record(const std::string& path) {
    context_.traceEverOn(true);
    trace_ = std::make_unique<VerilatedVcdC>();
    top_->trace(trace_.get(), 99);
    trace_->open(path.c_str());
  }

 private:
  VerilatedContext context_;
  std::unique_ptr<Circuit> top_;
  std::unique_ptr<VerilatedVcdC> trace_;
  int64_t cycle_ = 0;
};

// Prints signals over time, one column per cycle.
class Wave {
 public:
  // An empty text means "nothing useful here".
  void add(const std::string& name, const std::string& value) {
    for (auto& row : rows_) {
      if (row.first == name) return row.second.push_back(value);
    }
    rows_.push_back({name, {value}});
  }
  void add(const std::string& name, int value) { add(name, std::to_string(value)); }

  void print() const {
    std::printf("  %-10s", "cycle");
    for (size_t t = 0; !rows_.empty() && t < rows_[0].second.size(); t++) std::printf("%6zu", t);
    std::printf("\n");
    for (const auto& row : rows_) {
      std::printf("  %-10s", row.first.c_str());
      for (const std::string& v : row.second) std::printf("%6s", v.empty() ? "." : v.c_str());
      std::printf("\n");
    }
  }

 private:
  std::vector<std::pair<std::string, std::vector<std::string>>> rows_;
};

}  // namespace tnpu
