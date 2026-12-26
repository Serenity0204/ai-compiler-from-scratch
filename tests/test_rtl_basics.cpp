// Chapter 24: the first circuits against C++, with random inputs and random pauses.
#include <deque>
#include <random>

#include "Vcounter.h"
#include "Vrelu.h"
#include "Vrequantize.h"
#include "Vstream_fifo.h"
#include "Vswap.h"
#include "ch05_quantize/quant_math.h"
#include "ch24_rtl_basics/clocked.h"
#include "mini_test.h"

using namespace tnpu;

static std::mt19937 rng(1);
static int64_t between(int64_t a, int64_t b) { return std::uniform_int_distribution<int64_t>(a, b)(rng); }

static void test_relu() {
  Vrelu relu;
  for (int x = -128; x < 128; x++) {
    relu.x = static_cast<uint8_t>(x);
    relu.eval();
    expect(static_cast<int8_t>(relu.y) == std::max(x, 0), "relu(" + std::to_string(x) + ")");
  }
}

static void test_registers() {
  Clocked<Vcounter> counter;
  counter.reset();
  int expected = 0;
  for (int t = 0; t < 200; t++) {
    counter->enable = static_cast<uint8_t>(between(0, 1));
    counter.settle();
    expect(counter->count == expected, "the counter counts enabled cycles");
    if (counter->enable) expected = (expected + 1) % 16;  // 4 bits: 15 is followed by 0
    counter.tick();
  }
  Clocked<Vswap> swap;
  swap.reset();
  for (int t = 0; t < 10; t++) {
    expect(swap->a == (t % 2 ? 7 : 3) && swap->b == (t % 2 ? 3 : 7), "a and b exchange their values");
    swap.tick();
  }
}

// Whatever the pauses are: every word arrives once, in order, and never earlier than one cycle later.
static void test_fifo() {
  Clocked<Vstream_fifo> fifo;
  fifo.reset();
  std::deque<int> inside;
  int full = 0, empty = 0;
  for (int t = 0; t < 20000; t++) {
    int phase = t / 1000 % 3;  // both fast, slow receiver, slow sender
    fifo->in_valid = between(0, 3) >= (phase == 2 ? 3 : 1);
    fifo->out_ready = between(0, 3) >= (phase == 1 ? 3 : 1);
    fifo->in_data = static_cast<uint8_t>(between(0, 255));
    fifo.settle();
    expect(fifo->in_ready == (inside.size() < 2), "ready unless both slots are full");
    expect(fifo->out_valid == !inside.empty(), "valid unless empty");
    if (fifo->out_valid) expect(fifo->out_data == inside.front(), "first in, first out");
    full += inside.size() == 2;
    empty += inside.empty();
    bool put = fifo->in_valid && fifo->in_ready, take = fifo->out_valid && fifo->out_ready;
    if (take) inside.pop_front();
    if (put) inside.push_back(fifo->in_data);
    fifo.tick();
  }
  expect(full > 1000 && empty > 1000, "both extremes were tested");
}

static void test_requantize(bool pauses) {
  Clocked<Vrequantize> r;
  r.reset();
  std::deque<int> expected;
  int results = 0;
  while (results < 100000) {
    int32_t acc = static_cast<int32_t>(between(INT32_MIN, INT32_MAX)) >> between(0, 31);
    int32_t mult = static_cast<int32_t>(between(INT32_MIN, INT32_MAX)) >> between(0, 31);
    if (between(0, 99) == 0) acc = between(0, 1) ? INT32_MIN : INT32_MAX;
    if (between(0, 99) == 0) mult = between(0, 1) ? INT32_MIN : INT32_MAX;
    int shift = static_cast<int>(between(1, 62)), lo = static_cast<int>(between(-128, 127));
    int hi = static_cast<int>(between(lo, 127));
    r->acc = static_cast<uint32_t>(acc);
    r->mult = static_cast<uint32_t>(mult);
    r->shift = static_cast<uint8_t>(shift);
    r->lo = static_cast<uint8_t>(lo);
    r->hi = static_cast<uint8_t>(hi);
    r->in_valid = !pauses || between(0, 2) > 0;
    r->out_ready = !pauses || between(0, 2) > 0;
    r.settle();
    bool put = r->in_valid && r->in_ready;
    if (r->out_valid && r->out_ready) {
      expect(!expected.empty(), "no result without an input");
      expect(static_cast<int8_t>(r->out) == expected.front(), "same as quant_math.h");
      expected.pop_front();
      results++;
    }
    if (put) expected.push_back(clamp_i8(requantize(acc, mult, shift), lo, hi));
    r.tick();
  }
  if (!pauses) expect(r.cycle() == 100000 + 3, "one result per cycle after 3 cycles");
}

int main() {
  return run_tests({
      {"relu without a clock", test_relu},
      {"registers", test_registers},
      {"fifo with random pauses", test_fifo},
      {"requantize at full speed", [] { test_requantize(false); }},
      {"requantize with random pauses", [] { test_requantize(true); }},
  });
}
