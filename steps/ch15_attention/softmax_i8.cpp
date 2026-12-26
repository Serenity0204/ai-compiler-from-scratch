// Softmax with integers only: a lookup table replaces exp(), and one division per row is
// enough. Declared in ch05_quantize/quant_math.h, because the simulator must use it too.
#include <algorithm>
#include <cmath>

#include "ch01_graph/tensor.h"  // check()
#include "ch05_quantize/quant_math.h"

namespace tnpu {

// Table entries are fixed-point numbers with 20 fractional bits: 1.0 is stored as 2^20.
static const int kExpBits = 20;

std::vector<int32_t> make_exp_table(float scale) {
  std::vector<int32_t> table(kExpTableSize);
  for (int d = 0; d < kExpTableSize; d++) {
    table[d] = static_cast<int32_t>(std::lround(std::exp(-double{scale} * d) * (1 << kExpBits)));
  }
  return table;
}

void softmax_row_i8(const int8_t* x, int n, int valid, const int32_t* exp_table, int8_t* out) {
  // Pass 1: the largest input. Only the first `valid` entries take part, the rest are masked.
  int biggest = -128;
  for (int i = 0; i < valid; i++) biggest = std::max<int>(biggest, x[i]);

  // Pass 2: the sum of exp(x - biggest). The biggest entry contributes exactly 1.0.
  int64_t sum = 0;
  for (int i = 0; i < valid; i++) sum += exp_table[biggest - x[i]];

  // Pass 3: divide by the sum. Dividing is slow in hardware, so it is done once per row:
  // mult / 2^40 = 127 / sum. The rest is the requantization we already know.
  int32_t mult = static_cast<int32_t>((int64_t{127} << 40) / sum);
  for (int i = 0; i < n; i++) {
    out[i] = i < valid ? clamp_i8(requantize(exp_table[biggest - x[i]], mult, 40), 0, 127) : int8_t{0};
  }
}

}  // namespace tnpu
