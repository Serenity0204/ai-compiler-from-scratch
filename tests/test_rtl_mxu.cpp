// The matrix unit of chapter 27 against the simulator of chapter 6.
#include <random>

#include "Vloop_nest.h"
#include "Vmxu.h"
#include "ch27_mxu/engine_driver.h"
#include "mini_test.h"

using namespace tnpu;

static const int kSpm = 32 * 1024;
static std::mt19937 rng(27);
static int pick(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static void test_loops() {
  Clocked<Vloop_nest> loops;
  for (int round = 0; round < 200; round++) {
    int count[3], stride[3], base = pick(-3000, 3000);
    uint64_t counts = 0, strides = 0;
    for (int l = 0; l < 3; l++) {
      count[l] = pick(1, 6);
      stride[l] = pick(-200, 200);
      counts |= static_cast<uint64_t>(count[l]) << (16 * l);
      strides |= static_cast<uint64_t>(static_cast<uint16_t>(stride[l])) << (16 * l);
    }
    loops->count = counts;
    loops->stride = strides;
    loops->base = static_cast<uint16_t>(base);
    loops->start = 1;
    loops->step = 0;
    loops.tick();
    loops->start = 0;
    for (int i2 = 0; i2 < count[2]; i2++)
      for (int i1 = 0; i1 < count[1]; i1++)
        for (int i0 = 0; i0 < count[0]; i0++) {
          loops->step = 0;
          for (int wait = pick(0, 2); wait > 0; wait--) loops.tick();  // nothing may move without `step`
          loops->step = 1;
          loops.settle();
          int expected = base + i2 * stride[2] + i1 * stride[1] + i0 * stride[0];
          expect(static_cast<int16_t>(loops->value) == expected && !loops->done, "the same value as three for-loops");
          expect(loops->first == ((i0 == 0) | (i1 == 0) << 1 | (i2 == 0) << 2), "first");
          expect(loops->last == ((i0 == count[0] - 1) | (i1 == count[1] - 1) << 1 | (i2 == count[2] - 1) << 2), "last");
          loops.tick();
        }
    loops.settle();
    expect(loops->done, "done after the last iteration");
  }
}

struct Limits {
  int kernel = 3, stride = 2, side = 14, channels = 40;
};

// Places the four pieces of data one after the other. False if they do not fit.
static bool random_conv(const Limits& most, Instr& in) {
  in = Instr();
  in.op = Opcode::Conv;
  in.kernel = pick(1, most.kernel), in.stride = pick(1, most.stride);
  in.pad_top = pick(0, in.kernel - 1), in.pad_left = pick(0, in.kernel - 1);
  in.in_h = pick(in.kernel, std::max(in.kernel, most.side)), in.in_w = pick(in.kernel, std::max(in.kernel, most.side));
  in.in_c = pick(1, most.channels), in.out_c = pick(1, most.channels);
  in.out_h = (in.in_h + in.pad_top + pick(0, in.kernel - 1) - in.kernel) / in.stride + 1;
  in.out_w = (in.in_w + in.pad_left + pick(0, in.kernel - 1) - in.kernel) / in.stride + 1;
  int at = 0;
  auto place = [&](int bytes) {
    at += pick(0, 20);  // any address, not only multiples of 16
    int start = at;
    at += bytes;
    return start;
  };
  in.src = place(in.in_h * in.in_w * in.in_c);
  in.src2 = place(in.kernel * in.kernel * in.in_c * in.out_c);
  in.params = place(12 * in.out_c);
  in.dst = place(in.out_h * in.out_w * in.out_c);
  in.clamp_min = pick(0, 1) ? 0 : pick(-128, 0);
  in.clamp_max = pick(1, 127);
  return at <= kSpm;
}

// busy: how often the scratchpad says "wait", from 0 (never) to 9 (almost always). Every port gets a
// different number up to this one: some mistakes only show when one port is much slower than another.
static void compare(EngineDriver<Vmxu>& mxu, const Instr& in, int busy) {
  bool extreme = pick(0, 4) == 0;  // only -128 and 127
  for (uint8_t& b : mxu.memory) b = static_cast<uint8_t>(extreme ? (pick(0, 1) ? 127 : -128) : pick(-128, 127));
  for (int c = 0; c < in.out_c; c++) {
    int32_t p[3] = {pick(-100000, 100000), pick(1 << 30, 2147483647), pick(37, 43)};
    std::memcpy(&mxu.memory[static_cast<size_t>(in.params + 12 * c)], p, sizeof p);
  }
  std::vector<uint8_t> expected = run_on_simulator(mxu.memory, in);
  int each[3] = {pick(0, busy), pick(0, busy), pick(0, busy)};
  mxu.run(in, [&](int port) { return pick(0, 9) < each[port]; });
  expect(mxu.memory == expected, "same bytes in the whole scratchpad: " + to_string(in));
}

static void test_random(const Limits& most, int rounds) {
  EngineDriver<Vmxu> mxu(3, kSpm);  // one MXU for all instructions: nothing may be left over from the one before
  for (int n = 0; n < rounds;) {
    Instr in;
    if (!random_conv(most, in)) continue;
    compare(mxu, in, n % 3 == 0 ? 0 : pick(1, 9));
    n++;
  }
}

static void test_many_pixels() {
  // More than 128 pixels: the image is cut into strips.
  EngineDriver<Vmxu> mxu(3, kSpm);
  for (int width : {1, 7, 64, 65, 100, 128}) {
    Instr in;
    in.op = Opcode::Conv;
    in.in_w = in.out_w = width;
    in.in_h = in.out_h = std::min(300, 3000 / width);
    in.in_c = 2;
    in.out_c = 3;
    in.src2 = 8192, in.params = 8300, in.dst = 9000;
    in.clamp_max = 127;
    compare(mxu, in, 2);
  }
}

static void test_cycles() {
  // 9 positions of the kernel x 56 pixels, plus: preparing 6, first weights 16, array 31, output 56 and a few more.
  EngineDriver<Vmxu> mxu(3, kSpm);
  Instr in;
  in.op = Opcode::Conv;
  in.in_h = in.out_h = 2, in.in_w = in.out_w = 28, in.in_c = in.out_c = 16;
  in.kernel = 3, in.pad_top = in.pad_left = 1;
  in.src2 = 1024, in.params = 4096, in.dst = 8192;
  int64_t cycles = mxu.run(in);
  expect(cycles == 620, "a 3x3 convolution with 56 pixels takes " + std::to_string(cycles) + " cycles");
}

static void test_format() {
  Instr in;
  in.op = Opcode::Conv;
  in.out_h = in.out_w = 1;
  in.clamp_min = -128;
  in.src = 40000;
  PackedInstr p = pack(in);
  expect(p[3] == 40000 && (p[8] >> 16 & 0xFF) == 0x80, "fields are in their places");
  in.in_c = 70000;
  expect_error([&] { pack(in); }, "in_c does not fit");
  in.in_c = 1;
  in.out_w = 129;
  expect_error([&] { pack(in); }, "too wide");
}

int main() {
  return run_tests({{"loops", test_loops},
                    {"instruction format", test_format},
                    {"random convolutions", [] { test_random({3, 2, 14, 40}, 60); }},
                    {"larger kernels and strides", [] { test_random({7, 3, 14, 20}, 25); }},
                    {"fully connected layers", [] { test_random({1, 1, 1, 150}, 40); }},
                    {"tiny ones", [] { test_random({2, 1, 3, 3}, 200); }},
                    {"more than 128 pixels", test_many_pixels},
                    {"number of cycles", test_cycles}});
}
