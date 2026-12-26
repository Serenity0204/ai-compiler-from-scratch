// The nonlinear unit: lookup, softmax and LayerNorm, compared with the simulator.
#include <cmath>
#include <random>

#include "Vdivide_root.h"
#include "Vnonlinear.h"
#include "Vnonlinear_1.h"
#include "Vnonlinear_16.h"
#include "Vnonlinear_2.h"
#include "Vnonlinear_8.h"
#include "ch05_quantize/quant_math.h"
#include "ch27_mxu/engine_driver.h"
#include "mini_test.h"

using namespace tnpu;

static std::mt19937 rng(31);
static int pick(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
static const int kSpm = 32 * 1024;

// The division and the root alone, against integers in C++.
static void test_divide_root() {
  Clocked<Vdivide_root> unit;
  unit->start = 0;
  unit.reset();
  auto run = [&] {
    unit->start = 1;
    unit.tick();
    unit->start = 0;
    int cycles = 1;
    for (unit.settle(); !unit->done; unit.settle(), cycles++) {
      check(cycles < 100, "the division hangs");
      unit.tick();
    }
    unit.tick();
    return cycles;
  };
  for (int i = 0; i < 300; i++) {
    unit->norm = 0;
    unit->sum = i == 0 ? 1u << 20 : i == 1 ? ~0u : static_cast<uint32_t>(rng() | 1u << 20);
    int cycles = run();
    expect(unit->factor == static_cast<uint32_t>((uint64_t{127} << 40) / unit->sum), "127 * 2^40 / " + std::to_string(unit->sum));
    expect(cycles <= 20, "a division takes " + std::to_string(cycles) + " cycles");
  }
  for (int i = 0; i < 300; i++) {
    // The variance is n * s2 - s1 * s1 + eps. With n = 1 and s1 = 0 it can be chosen freely.
    uint64_t variance = std::max<uint64_t>(1, (uint64_t{rng()} << 32 | rng()) >> pick(3, 63));
    int s1 = pick(-1000, 1000);
    unit->norm = 1;
    unit->n = 1;
    unit->s1 = static_cast<uint64_t>(int64_t{s1}) & 0xFFFFFFFFF;
    unit->eps = pick(0, 1);
    if (variance <= unit->eps) variance = unit->eps + 1;
    unit->s2 = variance + static_cast<uint64_t>(int64_t{s1} * s1) - unit->eps;
    run();
    int k = 0;
    while (variance < uint64_t{1} << 60) variance *= 4, k++;
    uint64_t root = static_cast<uint64_t>(std::sqrt(static_cast<double>(variance)));
    while (root * root > variance) root--;
    while ((root + 1) * (root + 1) <= variance) root++;
    expect(unit->k == k, "the power of 4");
    expect(unit->factor == static_cast<uint32_t>((uint64_t{1} << 61) / root), "2^61 / " + std::to_string(root));
  }
}

static Instr instr(Opcode op, int rows, int width) {
  Instr in;
  in.op = op;
  in.in_h = in.out_h = rows, in.in_w = in.out_w = 1, in.in_c = in.out_c = width;
  in.params = pick(0, 60);
  in.src = 4300 + pick(0, 30);
  in.dst = pick(0, 2) ? in.src + rows * width + pick(0, 30) : in.src;  // sometimes on top of the input
  return in;
}

template <class Circuit>
static int64_t compare(EngineDriver<Circuit>& unit, const Instr& in, const std::vector<uint8_t>& table, int busy) {
  for (uint8_t& b : unit.memory) b = static_cast<uint8_t>(rng());
  std::memcpy(&unit.memory[static_cast<size_t>(in.params)], table.data(), table.size());
  std::vector<uint8_t> expected = run_on_simulator(unit.memory, in);
  int each[2] = {pick(0, busy), pick(0, busy)};
  int64_t cycles = unit.run(in, [&](int port) { return pick(0, 9) < each[port]; });
  expect(unit.memory == expected, "same bytes in the whole scratchpad: " + to_string(in));
  return cycles;
}

static std::vector<uint8_t> bytes_of(const std::vector<int32_t>& words) {
  std::vector<uint8_t> bytes(words.size() * 4);
  std::memcpy(bytes.data(), words.data(), bytes.size());
  return bytes;
}

static std::vector<uint8_t> norm_table(int width) {
  std::uniform_real_distribution<float> number(-3, 3);
  std::vector<float> gain, shift, scale_in, scale_out = {0.02f};
  float common = std::exp(number(rng) - 3);
  bool own_scales = pick(0, 1);
  for (int c = 0; c < width; c++) {
    gain.push_back(pick(0, 9) ? number(rng) : 0.0f);
    shift.push_back(number(rng));
    scale_in.push_back(own_scales ? common * std::exp(number(rng) / 2) : common);
  }
  return bytes_of(make_layer_norm_table(gain, shift, 1e-5f, scale_in, scale_out));
}

template <class Circuit>
static void random_instructions(const char* name, int count, int max_lines) {
  EngineDriver<Circuit> unit(2, kSpm);
  for (int i = 0; i < count; i++) {
    int busy = pick(0, 1) * 7;
    std::vector<uint8_t> table(256);
    for (uint8_t& b : table) b = static_cast<uint8_t>(rng());
    Instr in = instr(Opcode::VecLookup, pick(1, 6), pick(1, 80));
    compare(unit, in, table, busy);

    in = instr(Opcode::VecSoftmax, pick(1, 6), pick(8, 80));
    in.valid = pick(1, in.out_c - in.out_h + 1);
    compare(unit, in, bytes_of(make_exp_table(static_cast<float>(pick(1, 100)) / 500)), busy);

    in = instr(Opcode::VecLayerNorm, pick(1, 5), pick(1, std::min(200, max_lines)));
    compare(unit, in, norm_table(in.out_c), busy);
  }
  std::printf("       %s: %d instructions\n", name, 3 * count);
}
static void test_random() { random_instructions<Vnonlinear>("4 lanes", 60, 256); }
static void test_lanes() {
  random_instructions<Vnonlinear_1>("1 lane", 15, 64);
  random_instructions<Vnonlinear_2>("2 lanes", 15, 128);
  random_instructions<Vnonlinear_8>("8 lanes", 15, 200);
  random_instructions<Vnonlinear_16>("16 lanes", 15, 200);
}

// Rows that are easy to get wrong.
static void test_special_rows() {
  EngineDriver<Vnonlinear> unit(2, kSpm);
  for (int value : {-128, 0, 127}) {
    Instr norm = instr(Opcode::VecLayerNorm, 2, 96), softmax = instr(Opcode::VecSoftmax, 2, 64);
    softmax.valid = 1;
    for (const Instr& in : {norm, softmax}) {
      std::vector<uint8_t> table = in.op == Opcode::VecLayerNorm ? norm_table(96) : bytes_of(make_exp_table(0.1f));
      std::memcpy(&unit.memory[static_cast<size_t>(in.params)], table.data(), table.size());
      std::fill_n(&unit.memory[static_cast<size_t>(in.src)], in.out_h * in.out_c, static_cast<uint8_t>(value));
      std::vector<uint8_t> expected = run_on_simulator(unit.memory, in);
      unit.run(in);
      expect(unit.memory == expected, "all numbers are " + std::to_string(value) + ": " + to_string(in));
    }
  }
}

static void test_speed() {
  EngineDriver<Vnonlinear> unit(2, kSpm);
  struct Case { Opcode op; int rows, width, most; };
  for (const Case& c : {Case{Opcode::VecLookup, 64, 32, 550}, Case{Opcode::VecSoftmax, 7, 64, 620}, Case{Opcode::VecLayerNorm, 3, 96, 480}}) {
    Instr in = instr(c.op, c.rows, c.width);
    in.valid = 8;
    std::vector<uint8_t> table = c.op == Opcode::VecLayerNorm ? norm_table(c.width) : bytes_of(make_exp_table(0.1f));
    int64_t cycles = compare(unit, in, table, 0);
    std::printf("       %-8s %dx%d: %d cycles\n", opcode_name(c.op), c.rows, c.width, static_cast<int>(cycles));
    expect(cycles <= c.most, "slower than before");
  }
}

int main() {
  return run_tests({{"divide and root", test_divide_root},
                    {"random instructions", test_random},
                    {"1 to 16 lanes", test_lanes},
                    {"special rows", test_special_rows},
                    {"speed", test_speed}});
}
