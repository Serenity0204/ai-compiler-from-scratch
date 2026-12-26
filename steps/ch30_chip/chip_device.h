// chip_device.h - The circuit of the whole chip as a Device, so that the runtime of chapter 12 can
// use it like the simulator. It does what a driver does: write registers, wait, read registers.
#pragma once

#include <memory>

#include "ch06_simulator/simulator.h"
#include "ch28_dma_axi/axi_dram.h"

namespace tnpu {

// The registers, see registers.sv.
enum class Register { Start = 0x00, Status = 0x04, Program = 0x08, Count = 0x0C, Position = 0x10, Cycles = 0x14, Busy = 0x18 };

class ChipDevice : public Device {
 public:
  explicit ChipDevice(int64_t dram_bytes, DramConfig dram = DramConfig());
  ~ChipDevice() override;

  void write_dram(int64_t addr, const void* data, int64_t bytes) override;
  void read_dram(int64_t addr, void* data, int64_t bytes) const override;

  // Puts the program behind the data in the DRAM and runs it. The statistics come from the chip.
  SimStats run(const std::vector<Instr>& program, int position) override;

  // Records all signals of the next run() in a file for GTKWave.
  void record(const std::string& path);

  DramConfig& dram_config();

 private:
  struct Circuit;
  std::unique_ptr<Circuit> circuit_;
  int64_t data_bytes_;
};

// For the runtime: Session session(program, make_chip);
std::unique_ptr<Device> make_chip(const HwConfig& hw, int64_t dram_bytes);

}  // namespace tnpu
