// The DMA of chapter 28: every byte must arrive, and no other byte may change.
#include <random>

#include "Vcutter.h"
#include "Vdma.h"
#include "ch28_dma_axi/dma_driver.h"
#include "mini_test.h"

using namespace tnpu;

static const int kSpm = 32 * 1024, kDram = 256 * 1024;
static std::mt19937 rng(28);
static int pick(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static void test_cutter() {
  Clocked<Vcutter> cut;  // LIMIT = 8
  for (int round = 0; round < 300; round++) {
    int address = pick(0, 1000), stride = pick(-50, 200), bytes = pick(1, 60), pieces = pick(1, 5);
    cut->first_address = static_cast<uint32_t>(address);
    cut->stride = static_cast<uint32_t>(stride);
    cut->bytes = static_cast<uint16_t>(bytes);
    cut->pieces = static_cast<uint16_t>(pieces);
    cut->start = 1;
    cut->step = 0;
    cut.tick();
    cut->start = 0;
    cut->step = 1;
    for (int p = 0; p < pieces; p++) {
      for (int i = 0; i < bytes;) {
        cut.settle();
        int at = address + p * stride + i;
        int length = std::min(bytes - i, 8 - (at & 7));
        expect(static_cast<int32_t>(cut->address) == at && cut->length == length, "address and length of a part");
        expect(cut->piece_end == (i + length == bytes) && !cut->done, "the end of a piece");
        i += length;
        cut.tick();
      }
    }
    cut.settle();
    expect(cut->done, "done after the last part");
  }
}

using Driver = DmaDriver<Vdma>;

// Runs one transfer and compares the whole DRAM and the whole scratchpad with the simulator.
static int64_t compare(Driver& dma, const Instr& in, int busy) {
  for (uint8_t& b : dma.memory) b = static_cast<uint8_t>(rng());
  for (uint8_t& b : dma.dram.bytes()) b = static_cast<uint8_t>(rng());
  std::vector<uint8_t> spm = dma.memory, dram = dma.dram.bytes();
  for (int r = 0; r < in.rows; r++) {
    uint8_t* far = &dram[static_cast<size_t>(in.dram + r * in.dram_stride)];
    if (in.op == Opcode::DmaLoad) std::memcpy(&spm[static_cast<size_t>(in.dst + r * in.row_bytes)], far, static_cast<size_t>(in.row_bytes));
    else std::memcpy(far, &spm[static_cast<size_t>(in.src + r * in.row_bytes)], static_cast<size_t>(in.row_bytes));
  }
  int64_t cycles = dma.run(in, [&](int) { return pick(0, 9) < busy; });
  expect(dma.memory == spm, "the same scratchpad: " + to_string(in));
  expect(dma.dram.bytes() == dram, "the same DRAM: " + to_string(in));
  expect(dma.dram.idle() && !dma.engine->error, "nothing left on the bus: " + to_string(in));
  return cycles;
}

static Instr random_transfer(int max_rows, int max_bytes) {
  while (true) {
    int rows = pick(1, max_rows), bytes = pick(1, max_bytes);
    int stride = pick(0, 2) == 0 ? bytes : bytes + pick(0, 600);
    if (rows * bytes > kSpm || (rows - 1) * stride + bytes > kDram) continue;
    return dma_instr(pick(0, 1) ? Opcode::DmaLoad : Opcode::DmaStore, pick(0, kDram - (rows - 1) * stride - bytes), pick(0, kSpm - rows * bytes), rows, bytes, stride);
  }
}

static void test_random(int rounds, int max_rows, int max_bytes) {
  Driver dma(kSpm, kDram);
  for (int n = 0; n < rounds; n++) {
    int busy = pick(0, 2) * pick(0, 4);  // how often somebody says "wait"
    dma.dram.config.latency = pick(0, 40);
    dma.dram.config.max_waiting = pick(1, 8);
    dma.dram.config.stall = [busy] { return pick(0, 9) < busy; };
    compare(dma, random_transfer(max_rows, max_bytes), busy);
  }
}

static void test_edges() {
  Driver dma(kSpm, kDram);
  for (Opcode op : {Opcode::DmaLoad, Opcode::DmaStore}) {
    for (int start : {4096 - 9, 4096 - 8, 4096 - 1, 4096, 4097}) {
      for (int bytes : {1, 7, 8, 9, 2047, 2048, 2049, 4096, 4105}) compare(dma, dma_instr(op, start, 3, 1, bytes, bytes), 0);
    }
  }
}

static void test_speed() {
  Driver dma(kSpm, kDram);
  int64_t load = compare(dma, dma_instr(Opcode::DmaLoad, 0, 0, 1, 8192, 8192), 0);
  int64_t store = compare(dma, dma_instr(Opcode::DmaStore, 0, 0, 1, 8192, 8192), 0);
  expect(load < 1024 + 34 && store < 1024 + 34, "8 bytes per cycle: " + std::to_string(load) + " and " + std::to_string(store));
  int64_t before = dma.dram.stats.read_bursts;
  compare(dma, dma_instr(Opcode::DmaLoad, 0, 0, 32, 64, 64), 0);
  expect(dma.dram.stats.read_bursts == before + 1, "pieces without gaps are one burst");
}

static void test_wrong_address() {
  for (Opcode op : {Opcode::DmaLoad, Opcode::DmaStore}) {
    Driver dma(kSpm, 1024);
    dma.run(dma_instr(op, 1000, 0, 1, 64, 64));
    expect(dma.engine->error, "an address outside of the DRAM is reported");
  }
}

int main() {
  return run_tests({{"cutter", test_cutter},
                    {"small transfers", [] { test_random(400, 12, 60); }},
                    {"many rows", [] { test_random(60, 96, 300); }},
                    {"long rows", [] { test_random(60, 3, 9000); }},
                    {"around 4 KB", test_edges},
                    {"speed", test_speed},
                    {"wrong address", test_wrong_address}});
}
