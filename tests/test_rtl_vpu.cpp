// The vector unit of chapter 29 against the simulator of chapter 6.
#include <random>

#include "Vvpu.h"
#include "ch27_mxu/engine_driver.h"
#include "mini_test.h"

using namespace tnpu;

static const int kSpm = 32 * 1024;
static std::mt19937 rng(29);
static int pick(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

using Driver = EngineDriver<Vvpu>;

static void fill(Driver& vpu) {
  bool extreme = pick(0, 4) == 0;  // only -128 and 127
  for (uint8_t& b : vpu.memory) b = static_cast<uint8_t>(extreme ? (pick(0, 1) ? 127 : -128) : pick(-128, 127));
}

// busy: how often the scratchpad says "wait", from 0 (never) to 9 (almost always). Every port gets a
// different number up to this one: some mistakes only show when one port is much slower than another.
static int64_t compare(Driver& vpu, const Instr& in, int busy) {
  std::vector<uint8_t> expected = run_on_simulator(vpu.memory, in);
  int each[3] = {pick(0, busy), pick(0, busy), pick(0, busy)};
  int64_t cycles = vpu.run(in, [&](int port) { return pick(0, 9) < each[port]; });
  expect(vpu.memory == expected, "same bytes in the whole scratchpad: " + to_string(in));
  return cycles;
}

// Returns the first address of a new area, at any address, not only at multiples of 16.
static int place(int& at, int bytes) {
  int start = at + pick(0, 20);
  at = start + bytes;
  return start;
}

static Instr vector_instr(Opcode op, int h, int w, int c, int& at) {
  Instr in;
  in.op = op;
  in.in_h = in.out_h = h;
  in.in_w = in.out_w = w;
  in.in_c = in.out_c = c;
  in.src = place(at, h * w * c);
  if (op == Opcode::VecAdd) in.src2 = place(at, h * w * c);
  in.dst = place(at, h * w * c);
  in.mult_a = pick(1 << 28, 2147483647);
  in.mult_b = pick(-2147483647, 2147483647);
  in.shift = pick(28, 33);
  if (pick(0, 1)) in.clamp_min = 0;
  return in;
}

static void test_elementwise() {
  Driver vpu(3, kSpm);
  for (int n = 0; n < 300; n++) {
    int at = 0;
    Instr in = vector_instr(pick(0, 2) ? Opcode::VecAdd : Opcode::VecRelu, pick(1, 6), pick(1, 6), pick(1, 40), at);
    if (at > kSpm) continue;
    fill(vpu);
    compare(vpu, in, pick(0, 1) * pick(1, 9));
  }
}

static void test_in_place() {
  // The compiler may put the result on top of an input that nobody needs any more.
  Driver vpu(3, kSpm);
  for (int n = 0; n < 60; n++) {
    int at = 0;
    Instr in = vector_instr(n % 2 ? Opcode::VecAdd : Opcode::VecRelu, 1, pick(1, 10), pick(1, 60), at);
    in.dst = in.src;
    fill(vpu);
    compare(vpu, in, pick(0, 1) * pick(1, 9));
  }
}

static void test_per_channel() {
  Driver vpu(3, kSpm);
  for (int n = 0; n < 200; n++) {
    int at = 0;
    Instr in = vector_instr(Opcode::VecAdd, pick(1, 6), pick(1, 3), pick(1, 100), at);
    in.per_channel = 1;
    in.params = place(at, 12 * in.out_c);
    if (at > kSpm) continue;
    fill(vpu);
    for (int c = 0; c < in.out_c; c++) {
      int32_t p[3] = {pick(-2147483647, 2147483647), pick(-2147483647, 2147483647), pick(28, 34)};
      std::memcpy(&vpu.memory[static_cast<size_t>(in.params + 12 * c)], p, sizeof p);
    }
    compare(vpu, in, pick(0, 1) * pick(1, 9));
  }
}

static void test_pooling() {
  Driver vpu(3, kSpm);
  for (int n = 0; n < 300; n++) {
    Instr in;
    in.op = pick(0, 1) ? Opcode::VecMaxPool : Opcode::VecAvgPool;
    in.kernel = pick(1, 7);
    in.stride = pick(1, 3);
    in.pad_top = pick(0, in.kernel - 1), in.pad_left = pick(0, in.kernel - 1);
    in.in_h = pick(1, 12), in.in_w = pick(1, 12);
    in.in_c = in.out_c = pick(1, 40);
    in.out_h = std::max(1, in.in_h + in.pad_top - in.kernel) / in.stride + 1;
    in.out_w = std::max(1, in.in_w + in.pad_left - in.kernel) / in.stride + 1;
    int at = 0;
    in.src = place(at, in.in_h * in.in_w * in.in_c);
    in.dst = place(at, in.out_h * in.out_w * in.out_c);
    if (at > kSpm) continue;
    in.mult_a = pick(1 << 24, 1 << 30);
    in.shift = 30;
    in.clamp_max = pick(0, 127);
    fill(vpu);
    compare(vpu, in, pick(0, 1) * pick(1, 9));
  }
}

static void test_speed() {
  Driver vpu(3, kSpm);
  int at = 0;
  Instr add = vector_instr(Opcode::VecAdd, 1, 16, 256, at);
  fill(vpu);
  int64_t cycles = compare(vpu, add, 0);
  expect(cycles < 256 + 20, "16 additions per cycle: " + std::to_string(cycles));
}

int main() {
  return run_tests({{"add and relu", test_elementwise},
                    {"result on top of an input", test_in_place},
                    {"constants for every channel", test_per_channel},
                    {"pooling", test_pooling},
                    {"speed", test_speed}});
}
