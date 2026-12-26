#include "ch30_chip/chip_device.h"

#include "Vtinynpu.h"
#include "ch24_rtl_basics/clocked.h"
#include "ch27_mxu/instruction.h"

namespace tnpu {

// The chip, its clock and the DRAM next to it.
struct ChipDevice::Circuit {
  Circuit(size_t bytes, DramConfig config) : dram(bytes, std::move(config)) {
    chip->cpu_aw_valid = chip->cpu_w_valid = chip->cpu_ar_valid = 0;
    chip->cpu_b_ready = chip->cpu_r_ready = 1;
    chip->ar_ready = chip->r_valid = chip->aw_ready = chip->w_ready = chip->b_valid = 0;
    chip.reset();
  }

  // One cycle. The DRAM first shows its signals, then it sees the signals of the chip.
  void cycle() {
    dram.drive(chip);
    chip.settle();
    dram.sample(chip);
    for (int e = 0; e < kNumEngines; e++) {
      if (chip->trace_done >> e & 1) done[e].push_back(chip.cycle() + 1);
      if (chip->trace_start >> e & 1) started[e].push_back(chip.cycle());
    }
    chip.tick();
  }

  void write(Register r, uint32_t value) {
    chip->cpu_aw_valid = chip->cpu_w_valid = 1;
    chip->cpu_aw_addr = static_cast<uint8_t>(r);
    chip->cpu_w_data = value;
    do chip.settle(); while (!chip->cpu_aw_ready && (cycle(), true));
    cycle();
    chip->cpu_aw_valid = chip->cpu_w_valid = 0;
    cycle();  // the answer
  }

  uint32_t read(int address) {
    chip->cpu_ar_valid = 1;
    chip->cpu_ar_addr = static_cast<uint8_t>(address);
    cycle();
    chip->cpu_ar_valid = 0;
    chip.settle();
    check(chip->cpu_r_valid, "the chip does not answer");
    uint32_t value = chip->cpu_r_data;
    cycle();
    return value;
  }
  uint32_t read(Register r) { return read(static_cast<int>(r)); }

  Clocked<Vtinynpu> chip;
  AxiDram dram;
  std::vector<int64_t> started[kNumEngines], done[kNumEngines];  // cycles, for the timeline
};

ChipDevice::ChipDevice(int64_t dram_bytes, DramConfig dram)
    : circuit_(std::make_unique<Circuit>(static_cast<size_t>(dram_bytes), std::move(dram))), data_bytes_(dram_bytes) {}
ChipDevice::~ChipDevice() = default;

DramConfig& ChipDevice::dram_config() { return circuit_->dram.config; }
void ChipDevice::record(const std::string& path) { circuit_->chip.record(path); }

void ChipDevice::write_dram(int64_t addr, const void* data, int64_t bytes) {
  check(addr >= 0 && bytes >= 0 && addr + bytes <= data_bytes_, "write_dram: out of range");
  if (bytes > 0) std::memcpy(&circuit_->dram.bytes()[static_cast<size_t>(addr)], data, static_cast<size_t>(bytes));
}

void ChipDevice::read_dram(int64_t addr, void* data, int64_t bytes) const {
  check(addr >= 0 && bytes >= 0 && addr + bytes <= data_bytes_, "read_dram: out of range");
  if (bytes > 0) std::memcpy(data, &circuit_->dram.bytes()[static_cast<size_t>(addr)], static_cast<size_t>(bytes));
}

std::unique_ptr<Device> make_chip(const HwConfig& hw, int64_t dram_bytes) {
  check(hw.mxu_rows == 16 && hw.mxu_cols == 16 && hw.vpu_lanes == 16 && hw.spm_bytes == 32 * 1024 && hw.dram_bytes_per_cycle == 8,
        "this program was compiled for other hardware");
  return std::make_unique<ChipDevice>(dram_bytes);
}

SimStats ChipDevice::run(const std::vector<Instr>& program, int position) {
  Circuit& c = *circuit_;
  check(program.size() < 65536, "the chip counts instructions with 16 bits");
  // The program goes behind the data, at a multiple of 64.
  size_t at = (static_cast<size_t>(data_bytes_) + 63) / 64 * 64;
  c.dram.bytes().resize(at + program.size() * sizeof(PackedInstr));
  for (size_t i = 0; i < program.size(); i++) {
    const Instr& in = program[i];
    check(int64_t{position} * in.dram_step <= in.dram_span || engine_of(in.op) != DMA, "this position does not exist in: " + to_string(in));
    PackedInstr p = pack(in);
    std::memcpy(&c.dram.bytes()[at + i * sizeof p], p.data(), sizeof p);
  }
  for (auto& times : c.started) times.clear();
  for (auto& times : c.done) times.clear();
  DramStats before = c.dram.stats;

  c.write(Register::Program, static_cast<uint32_t>(at));
  c.write(Register::Count, static_cast<uint32_t>(program.size()));
  c.write(Register::Position, static_cast<uint32_t>(position));
  int64_t begin = c.chip.cycle() + 1;
  c.write(Register::Start, 1);
  size_t finished = 0;
  int64_t progress = begin;  // when the last instruction finished
  while ((c.read(Register::Status) & 2) == 0) {
    size_t now = c.done[DMA].size() + c.done[MXU].size() + c.done[VPU].size();
    if (now > finished) finished = now, progress = c.chip.cycle();
    check(c.chip.cycle() - progress < 1000000, "the chip hangs, " + std::to_string(finished) + " instructions are finished");
    for (int i = 0; i < 100; i++) c.cycle();
  }
  check((c.read(Register::Status) & 4) == 0, "the chip used an address that does not exist");

  SimStats s;
  s.total_cycles = c.read(Register::Cycles);
  for (int e = 0; e < kNumEngines; e++) s.busy_cycles[e] = c.read(static_cast<int>(Register::Busy) + 4 * e);
  s.dram_read_bytes = (c.dram.stats.read_beats - before.read_beats) * kBeat;
  s.dram_write_bytes = (c.dram.stats.write_beats - before.write_beats) * kBeat;
  size_t next[kNumEngines] = {0, 0, 0};  // every engine works in the order of the program
  for (size_t i = 0; i < program.size(); i++) {
    const Instr& in = program[i];
    int e = engine_of(in.op);
    size_t k = next[e]++;
    s.trace.push_back({static_cast<int>(i), e, c.started[e].at(k) - begin, c.done[e].at(k) - begin});
    if (in.op == Opcode::Conv) s.macs += int64_t{in.out_h} * in.out_w * in.out_c * in.kernel * in.kernel * in.in_c;
  }
  return s;
}

}  // namespace tnpu
