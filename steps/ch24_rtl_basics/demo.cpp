// Chapter 24 demo: the first circuits, simulated clock cycle by clock cycle.
#include <chrono>
#include <cstdio>
#include <deque>
#include <random>
#include <string>

#include "Vcounter.h"
#include "Vrelu.h"
#include "Vrequantize.h"
#include "Vstream_fifo.h"
#include "Vswap.h"
#include "ch05_quantize/quant_math.h"
#include "ch24_rtl_basics/clocked.h"

using namespace tnpu;

static void show_relu() {
  std::printf("== 1. Wires only: ReLU ==\n");
  Vrelu relu;
  for (int x : {5, -3, 127, -128, 0}) {
    relu.x = static_cast<uint8_t>(x);
    relu.eval();  // there is no clock: the output simply follows the input
    std::printf("  x = %4d  ->  y = %3d\n", x, static_cast<int8_t>(relu.y));
  }
}

static void show_counter(const std::string& vcd) {
  std::printf("\n== 2. A register: counting ==\n");
  Clocked<Vcounter> counter;
  if (!vcd.empty()) counter.record(vcd);
  counter.reset();
  Wave wave;
  for (int enable : {1, 1, 0, 0, 1, 1, 1}) {
    counter->enable = enable;
    counter.settle();
    wave.add("enable", enable);
    wave.add("count", counter->count);
    counter.tick();
  }
  wave.print();
  if (!vcd.empty()) std::printf("  the waveform is in %s\n", vcd.c_str());
}

static void show_swap() {
  std::printf("\n== 3. All registers change together: swapping ==\n");
  Clocked<Vswap> swap;
  swap.reset();
  Wave wave;
  for (int t = 0; t < 4; t++) {
    swap.settle();
    wave.add("a", swap->a);
    wave.add("b", swap->b);
    swap.tick();
  }
  wave.print();
}

static void show_fifo() {
  std::printf("\n== 4. valid and ready: a fast sender, a slow receiver ==\n");
  Clocked<Vstream_fifo> fifo;
  fifo.reset();
  Wave wave;
  int next = 1;
  for (int t = 0; t < 9; t++) {
    fifo->in_valid = 1;
    fifo->in_data = static_cast<uint8_t>(next);
    fifo->out_ready = t % 3 == 2;  // the receiver takes a word only in every third cycle
    fifo.settle();
    bool sent = fifo->in_ready != 0, taken = fifo->out_valid && fifo->out_ready;
    wave.add("in_data", next);
    wave.add("in_ready", fifo->in_ready);
    wave.add("out_data", fifo->out_valid ? std::to_string(fifo->out_data) : "");
    wave.add("out_ready", fifo->out_ready);
    wave.add("sent", sent ? "yes" : "");
    wave.add("received", taken ? std::to_string(fifo->out_data) : "");
    fifo.tick();
    if (sent) next++;
  }
  wave.print();
}

struct Job {
  int32_t acc, mult;
  int shift, lo, hi;
};

static void set_inputs(Clocked<Vrequantize>& r, const Job& j) {
  r->acc = static_cast<uint32_t>(j.acc);
  r->mult = static_cast<uint32_t>(j.mult);
  r->shift = static_cast<uint8_t>(j.shift);
  r->lo = static_cast<uint8_t>(j.lo);
  r->hi = static_cast<uint8_t>(j.hi);
}

static void show_requantize() {
  std::printf("\n== 5. A pipeline: requantize, by hand ==\n");
  const std::vector<Job> jobs = {{1000, 93, 10, -128, 127}, {2000, 93, 10, -128, 127}, {-1000, 93, 10, 0, 127}};
  for (const Job& j : jobs) {
    int64_t product = int64_t{j.acc} * j.mult, rounded = product + (int64_t{1} << (j.shift - 1));
    int64_t shifted = rounded >> j.shift;
    std::printf("  %5d x %d = %7lld   + %d = %7lld   >> %d = %4lld   in [%d, %d]: %d\n", j.acc, j.mult,
                static_cast<long long>(product), 1 << (j.shift - 1), static_cast<long long>(rounded), j.shift,
                static_cast<long long>(shifted), j.lo, j.hi, clamp_i8(shifted, j.lo, j.hi));
  }

  Clocked<Vrequantize> r;
  r.reset();
  r->out_ready = 1;
  Wave wave;
  for (size_t t = 0; t < 7; t++) {
    r->in_valid = t < jobs.size();
    if (r->in_valid) set_inputs(r, jobs[t]);
    r.settle();
    wave.add("acc", r->in_valid ? std::to_string(jobs[t].acc) : "");
    wave.add("out", r->out_valid ? std::to_string(static_cast<int8_t>(r->out)) : "");
    r.tick();
  }
  wave.print();
}

static void compare_with_cpp() {
  std::printf("\n== 6. One million random numbers: the circuit against quant_math.h ==\n");
  std::mt19937 rng(24);
  auto between = [&](int64_t a, int64_t b) { return std::uniform_int_distribution<int64_t>(a, b)(rng); };
  const int total = 1000000;
  Clocked<Vrequantize> r;
  r.reset();
  r->out_ready = 1;
  std::deque<int8_t> expected;
  int checked = 0, different = 0;
  auto start = std::chrono::steady_clock::now();
  for (int sent = 0; checked < total;) {
    r->in_valid = sent < total;
    if (r->in_valid) {
      Job j = {static_cast<int32_t>(between(-3000000, 3000000)), static_cast<int32_t>(between(1 << 30, INT32_MAX)),
               static_cast<int>(between(36, 48)), between(0, 1) ? 0 : -128, 127};
      set_inputs(r, j);
      expected.push_back(clamp_i8(requantize(j.acc, j.mult, j.shift), j.lo, j.hi));
      sent++;
    }
    r.settle();
    if (r->out_valid) {
      if (static_cast<int8_t>(r->out) != expected.front()) different++;
      expected.pop_front();
      checked++;
    }
    r.tick();
  }
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf("  %d results, %d different\n", checked, different);
  std::printf("  %lld clock cycles: one result per cycle, and 3 cycles until the first one\n",
              static_cast<long long>(r.cycle()));
  std::fprintf(stderr, "  (%.1f million cycles per second on this computer)\n", r.cycle() / seconds / 1e6);
  if (different != 0) std::exit(1);
}

int main(int argc, char** argv) {
  show_relu();
  show_counter(argc > 1 ? argv[1] : "");
  show_swap();
  show_fifo();
  show_requantize();
  compare_with_cpp();
}
