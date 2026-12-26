// engine_driver.h - Tests one engine alone. The scratchpad is replaced by an array in C++ that
// makes the engine wait now and then, like the real one does when others are using it.
#pragma once

#include <cstring>
#include <functional>
#include <vector>

#include "ch06_simulator/simulator.h"
#include "ch24_rtl_basics/clocked.h"
#include "ch26_spm/bits.h"
#include "ch27_mxu/instruction.h"

namespace tnpu {

// What the simulator of chapter 6 makes of this scratchpad: the expected result.
inline std::vector<uint8_t> run_on_simulator(const std::vector<uint8_t>& spm, const Instr& in, int position = 0) {
  HwConfig hw;
  hw.spm_bytes = static_cast<int>(spm.size());
  Simulator simulator(hw, hw.spm_bytes);
  simulator.write_dram(0, spm.data(), hw.spm_bytes);
  Instr load, store;  // the whole scratchpad, before and after
  load.rows = 1;
  load.row_bytes = load.dram_stride = hw.spm_bytes;
  store = load;
  store.op = Opcode::DmaStore;
  simulator.run({load, in, store}, position);
  std::vector<uint8_t> out(spm.size());
  simulator.read_dram(0, out.data(), hw.spm_bytes);
  return out;
}

// When a port was used while one instruction ran. Cycles count from the start of the instruction.
struct PortUse {
  int64_t first = -1, last = -1, count = 0;
};

template <class Engine>
class EngineDriver {
 public:
  EngineDriver(int ports, int spm_bytes) : memory(static_cast<size_t>(spm_bytes), 0), answers_(static_cast<size_t>(ports)) {
    engine->in_valid = 0;
    engine->req_ready = 0;
    engine->rsp_valid = 0;
    engine.reset();
  }

  // Runs one instruction. `wait(port)` returns true if the memory has no time for this port now.
  // Returns the number of cycles from handing over the instruction to `done`.
  int64_t run(const Instr& in, const std::function<bool(int)>& wait = [](int) { return false; }) {
    PackedInstr p = pack(in);
    for (int i = 0; i < 16; i++) engine->in[i] = p[static_cast<size_t>(i)];
    engine->in_valid = 1;
    start_ = engine.cycle();
    use.assign(answers_.size(), PortUse());
    bool done = false;
    while (!done) {
      check(engine.cycle() - start_ < 2000000, "the engine hangs: " + to_string(in));
      done = cycle(wait);
      engine->in_valid = 0;
    }
    return engine.cycle() - start_;
  }

  // Called in every cycle, before and after the outputs of the engine settle. The DMA needs them.
  std::function<void()> before = [] {}, after = [] {};

  Clocked<Engine> engine;
  std::vector<uint8_t> memory;
  std::vector<PortUse> use;  // of the last instruction

 private:
  struct Answer { bool valid = false; uint8_t data[16]; };

  bool cycle(const std::function<bool(int)>& wait) {
    int ports = static_cast<int>(answers_.size());
    for (int p = 0; p < ports; p++) {
      const Answer& a = answers_[static_cast<size_t>(p)];
      set_bits(engine->rsp_valid, p, 1, a.valid);
      for (int i = 0; i < 16; i++) set_bits(engine->rsp_data, p * 128 + i * 8, 8, a.valid ? a.data[i] : 0xEE);
      set_bits(engine->req_ready, p, 1, !wait(p));
    }
    before();
    engine.settle();
    after();
    for (int p = 0; p < ports; p++) {
      Answer& a = answers_[static_cast<size_t>(p)];
      a.valid = false;
      if (!get_bits(engine->req_valid, p, 1) || !get_bits(engine->req_ready, p, 1)) continue;
      PortUse& u = use[static_cast<size_t>(p)];
      if (u.count++ == 0) u.first = engine.cycle() - start_;
      u.last = engine.cycle() - start_;
      size_t address = get_bits(engine->req_addr, p * 16, 16), bytes = get_bits(engine->req_len, p * 5, 5);
      check(bytes >= 1 && bytes <= 16 && address + bytes <= memory.size(), "the engine left the scratchpad");
      bool write = get_bits(engine->req_write, p, 1) != 0;
      for (size_t i = 0; write && i < bytes; i++) {
        memory[address + i] = static_cast<uint8_t>(get_bits(engine->req_data, p * 128 + static_cast<int>(i) * 8, 8));
      }
      if (write) continue;
      a.valid = true;
      std::memset(a.data, 0, sizeof a.data);
      std::memcpy(a.data, &memory[address], bytes);
    }
    bool done = engine->done;
    engine.tick();
    return done;
  }

  std::vector<Answer> answers_;
  int64_t start_ = 0;
};

}  // namespace tnpu
