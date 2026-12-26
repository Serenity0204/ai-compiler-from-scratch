// Chapter 28 demo: the DMA moves data between the DRAM and the scratchpad over an AXI4 bus.
#include <algorithm>
#include <cstdio>
#include <random>

#include "Vdma.h"
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch19_mini_gpt/text_generator.h"
#include "ch28_dma_axi/dma_driver.h"
#include "common/demo_util.h"

using namespace tnpu;

static const int kSpm = 32 * 1024;
using Driver = DmaDriver<Vdma>;

static void one_small_load() {
  std::printf("== 1. Load 20 bytes from address 1005 ==\n");
  DramConfig fast;
  fast.latency = 3;
  Driver dma(kSpm, 8192, fast);
  for (size_t i = 0; i < 8192; i++) dma.dram.bytes()[i] = static_cast<uint8_t>(i % 100);  // address 1005 holds 5
  Wave w;
  dma.after = [&] {
    auto& bus = dma.engine;
    dma.dram.sample(bus);
    bool ar = bus->ar_valid && bus->ar_ready, r = bus->r_valid && bus->r_ready, write = bus->req_valid && bus->req_ready;
    w.add("ar_addr", ar ? std::to_string(bus->ar_addr) : "");
    w.add("ar_len", ar ? std::to_string(bus->ar_len) : "");
    w.add("r_data[0]", r ? std::to_string(bus->r_data & 0xFF) : "");
    w.add("r_last", r ? std::to_string(bus->r_last) : "");
    w.add("SPM addr", write ? std::to_string(bus->req_addr) : "");
    w.add("SPM bytes", write ? std::to_string(bus->req_len) : "");
    w.add("done", bus->done);
  };
  dma.run(dma_instr(Opcode::DmaLoad, 1005, 200, 1, 20, 20));
  w.print();
  std::printf("  scratchpad from 200:");
  for (size_t i = 0; i < 20; i++) std::printf(" %d", dma.memory[200 + i]);
  std::printf("\n");
}

static void one_small_store() {
  std::printf("\n== 2. Store 10 bytes to address 1005: which bytes may the DRAM write? ==\n");
  Driver dma(kSpm, 8192);
  int beat = 0;
  dma.after = [&] {
    auto& bus = dma.engine;
    dma.dram.sample(bus);
    if (!bus->w_valid || !bus->w_ready) return;
    std::printf("  beat %d, bytes %d to %d, w_strb", beat, 1000 + beat * 8, 1007 + beat * 8);
    for (int i = 0; i < 8; i++) std::printf(" %d", bus->w_strb >> i & 1);
    std::printf(", w_last %d\n", bus->w_last);
    beat++;
  };
  dma.run(dma_instr(Opcode::DmaStore, 1005, 0, 1, 10, 10));
}

static void long_load() {
  std::printf("\n== 3. Load 5000 bytes from address 3000: cut into bursts ==\n");
  Driver dma(kSpm, 64 * 1024);
  dma.after = [&] {
    auto& bus = dma.engine;
    dma.dram.sample(bus);
    if (!bus->ar_valid || !bus->ar_ready) return;
    int beats = bus->ar_len + 1, address = static_cast<int>(bus->ar_addr);
    std::printf("  cycle %2d: %3d beats, addresses %5d to %5d\n", static_cast<int>(dma.engine.cycle()), beats, address, address + beats * 8 - 1);
  };
  dma.run(dma_instr(Opcode::DmaLoad, 3000, 0, 1, 5000, 5000));
}

static void how_many_waiting() {
  std::printf("\n== 4. Load 64 separate rows of 24 bytes ==\n  requests at once    cycles\n");
  for (int waiting : {1, 2, 4, 8, 16}) {
    DramConfig config;
    config.max_waiting = waiting;
    Driver dma(kSpm, 64 * 1024, config);
    int64_t cycles = dma.run(dma_instr(Opcode::DmaLoad, 0, 0, 64, 24, 512));
    std::printf("  %16d  %8d\n", waiting, static_cast<int>(cycles));
  }
  Instr in = dma_instr(Opcode::DmaLoad, 0, 0, 64, 24, 512);
  std::printf("  the formula of chapter 6 says %d\n", static_cast<int>(instr_cycles(HwConfig(), in)));
}

static void against_the_formula(const char* name, const Program& p) {
  Driver dma(kSpm, static_cast<size_t>(p.dram_bytes) + 16);
  int64_t cycles = 0, formula = 0, n = 0;
  for (const Instr& in : p.instrs) {
    if (engine_of(in.op) != DMA) continue;
    cycles += dma.run(in);
    formula += instr_cycles(HwConfig(), in);
    n++;
  }
  std::printf("  %-9s %6d %9d %9d %8.2f\n", name, static_cast<int>(n), static_cast<int>(formula), static_cast<int>(cycles),
              static_cast<double>(cycles) / static_cast<double>(formula));
}

static void random_transfers() {
  std::printf("\n== 6. Random transfers, everybody pauses at random ==\n");
  std::mt19937 rng(1);
  auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
  const int bytes = 64 * 1024;
  Driver dma(kSpm, bytes);
  int n = 0;
  int64_t moved = 0, different = 0;
  while (n < 500) {
    int rows = pick(1, 40), row = pick(1, 400), stride = row + pick(0, 1) * pick(0, 500);
    if (rows * row > kSpm || rows * stride > bytes) continue;
    bool load = pick(0, 1) == 1;
    Instr in = dma_instr(load ? Opcode::DmaLoad : Opcode::DmaStore, pick(0, bytes - rows * stride), pick(0, kSpm - rows * row), rows, row, stride);
    for (uint8_t& b : dma.memory) b = static_cast<uint8_t>(rng());
    std::vector<uint8_t> spm = dma.memory, dram = dma.dram.bytes();
    for (int r = 0; r < rows; r++) {
      uint8_t* far = &dram[static_cast<size_t>(in.dram + r * stride)];
      uint8_t* near = &spm[static_cast<size_t>((load ? in.dst : in.src) + r * row)];
      std::memcpy(load ? near : far, load ? far : near, static_cast<size_t>(row));
    }
    int busy = pick(0, 6);
    dma.dram.config.stall = [&, busy] { return pick(0, 9) < busy; };
    dma.run(in, [&](int) { return pick(0, 9) < busy; });
    for (size_t i = 0; i < spm.size(); i++) different += spm[i] != dma.memory[i];
    for (size_t i = 0; i < dram.size(); i++) different += dram[i] != dma.dram.bytes()[i];
    moved += int64_t{rows} * row;
    n++;
  }
  std::printf("  %d transfers, %lld bytes moved, %lld bytes are different\n", n, static_cast<long long>(moved), static_cast<long long>(different));
  check(different == 0, "the DMA is wrong");
}

int main() {
  one_small_load();
  one_small_store();
  long_load();
  how_many_waiting();

  std::printf("\n== 5. All DMA instructions of three models ==\n  model      count   formula   circuit    ratio\n");
  for (const std::string model : {"cnn", "mlp"}) {
    Graph g = load_tgraph("models/" + model + ".tgraph");
    against_the_formula(model.c_str(), compile_model(g, load_idx_images("models/data/calib-images.idx", 8), CompileOptions()).program);
  }
  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  std::vector<int> text = Characters("models/mini_gpt.vocab").encode(read_text_file("models/mini_gpt.valid.txt"));
  text.resize(static_cast<size_t>(4 * w.context));
  against_the_formula("mini GPT", compile_gpt(w, w.context, text, CompileOptions()).program);

  random_transfers();
  return 0;
}
