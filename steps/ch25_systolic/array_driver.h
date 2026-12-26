// array_driver.h - Feeds a systolic array: weights and vectors, at the same time if possible.
#pragma once

#include <deque>
#include <vector>

#include "ch01_graph/tensor.h"  // check()
#include "ch24_rtl_basics/clocked.h"

namespace tnpu {

using Row = std::vector<int32_t>;

// Bits first .. first + bits - 1 of a signal. Verilator stores up to 64 bits in one integer,
// and longer signals in an array of 32-bit words.
template <class Signal>
int32_t get_signed(const Signal& signal, int first, int bits) {
  uint64_t value = 0;
  for (int i = 0; i < bits; i++) {
    int at = first + i;
    uint64_t bit = 0;
    if constexpr (std::is_integral_v<Signal>) bit = (static_cast<uint64_t>(signal) >> at) & 1;
    else bit = (signal[at / 32] >> (at % 32)) & 1;
    value |= bit << i;
  }
  int64_t sign = int64_t{1} << (bits - 1);
  return static_cast<int32_t>((static_cast<int64_t>(value) ^ sign) - sign);
}

template <class Signal>
void set_byte(Signal& signal, int index, int value) {
  uint64_t byte = static_cast<uint8_t>(value);
  if constexpr (std::is_integral_v<Signal>) {
    uint64_t cleared = static_cast<uint64_t>(signal) & ~(uint64_t{0xFF} << (8 * index));
    signal = static_cast<Signal>(cleared | byte << (8 * index));
  } else {
    int shift = 8 * (index % 4);
    signal[index / 4] = static_cast<uint32_t>((signal[index / 4] & ~(0xFFu << shift)) | byte << shift);
  }
}

// One set of weights (weights[r][c]) and all vectors that are multiplied by it.
struct Batch {
  std::vector<Row> weights;
  std::vector<Row> vectors;
};

struct ArrayResult {
  std::vector<Row> out;    // one row per vector, in order
  int64_t cycles = 0;      // until the last result is there
  int64_t busy = 0;        // cycles in which a vector went in
};

// Vectors go in as early as possible. The weights of the next batch are loaded in the background.
// `pause(cycle)` returns true if no vector may go in: the memory is busy, for example.
template <class Array, class Pause>
ArrayResult run_array(Clocked<Array>& array, int rows, int cols, int sum_bits, const std::vector<Batch>& batches, Pause pause) {
  ArrayResult result;
  size_t expected = 0;
  for (const Batch& b : batches) {
    check(!b.vectors.empty(), "run_array: every batch needs a vector");
    expected += b.vectors.size();
  }
  size_t batch = 0, vector = 0;   // what goes in next
  size_t loading = 0;             // the batch whose weights are being loaded
  int column = 0;                 // its next column

  array.reset();
  while (result.out.size() < expected) {
    // A batch may start when all its weights have been sent in earlier cycles.
    bool can_feed = batch < batches.size() && loading > batch && !pause(array.cycle());
    array->in_valid = can_feed;
    array->in_take = can_feed && vector == 0;
    if (can_feed) {
      for (int r = 0; r < rows; r++) set_byte(array->in_x, r, batches[batch].vectors[vector][static_cast<size_t>(r)]);
    }
    // There is one waiting weight per PE. It is free again as soon as the batch before has started.
    bool can_load = loading < batches.size() && (loading == batch || (loading == batch + 1 && (vector > 0 || can_feed)));
    array->load_valid = can_load;
    array->load_col = static_cast<uint8_t>(column);
    if (can_load) {
      for (int r = 0; r < rows; r++) set_byte(array->load_w, r, batches[loading].weights[static_cast<size_t>(r)][static_cast<size_t>(column)]);
    }

    array.settle();
    if (array->out_valid) {
      Row out;
      for (int c = 0; c < cols; c++) out.push_back(get_signed(array->out_sum, c * sum_bits, sum_bits));
      result.out.push_back(out);
    }
    array.tick();

    if (can_feed) {
      result.busy++;
      if (++vector == batches[batch].vectors.size()) { batch++; vector = 0; }
    }
    if (can_load && ++column == cols) { loading++; column = 0; }
  }
  result.cycles = array.cycle();
  return result;
}

// The same calculation in C++: the definition of a matrix product.
inline std::vector<Row> multiply(const Batch& b) {
  std::vector<Row> out;
  for (const Row& x : b.vectors) {
    Row sums(b.weights[0].size(), 0);
    for (size_t c = 0; c < sums.size(); c++) {
      for (size_t r = 0; r < x.size(); r++) sums[c] += x[r] * b.weights[r][c];
    }
    out.push_back(sums);
  }
  return out;
}

}  // namespace tnpu
