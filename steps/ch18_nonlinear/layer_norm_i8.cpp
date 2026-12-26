// LayerNorm with integers only. Declared in ch05_quantize/quant_math.h, because the simulator
// must use it too.
//
// For a row of N numbers v, let S1 = sum of v and S2 = sum of v^2. Then
//     N x (v - mean)        = N*v - S1
//     N x standard deviation = sqrt(N*S2 - S1*S1)
// so (v - mean) / deviation = (N*v - S1) / sqrt(N*S2 - S1*S1). Everything below the root is an
// exact integer: nothing is lost by rounding the mean. (v = x times the weight of its channel.)
#include "ch05_quantize/quant_math.h"

namespace tnpu {

// Largest r with r*r <= v, found one bit at a time from the top.
static int64_t integer_sqrt(int64_t v) {
  int64_t r = 0;
  for (int bit = 30; bit >= 0; bit--) {
    int64_t larger = r | (int64_t{1} << bit);
    if (larger * larger <= v) r = larger;
  }
  return r;
}

void layer_norm_row_i8(const int8_t* x, int n, const int32_t* table, int8_t* out) {
  const int32_t* channel = table + kLayerNormHeader;

  // Pass 1: the sum and the sum of squares.
  int64_t s1 = 0, s2 = 0;
  for (int c = 0; c < n; c++) {
    int64_t v = int64_t{x[c]} * channel[c * kLayerNormWords];
    s1 += v;
    s2 += v * v;
  }
  int64_t small = (int64_t{table[1]} << 31) + table[0];  // eps: never divide by zero
  int64_t variance = n * s2 - s1 * s1 + small;

  // One root and one division per row. Multiplying by 4^k first keeps 31 good bits in the root.
  int k = 0;
  while (variance < (int64_t{1} << 60)) {
    variance *= 4;
    k++;
  }
  int64_t inverse = (int64_t{1} << 61) / integer_sqrt(variance);

  // Pass 2: normalize, then apply gain and shift of this channel.
  for (int c = 0; c < n; c++) {
    const int32_t* p = channel + c * kLayerNormWords;  // {weight, mult, shift, bias}
    int64_t distance = int64_t{n} * x[c] * p[0] - s1;
    int64_t z = rounding_shift(distance * inverse, 61 - kNormBits - k);
    int64_t scaled = rounding_shift(z * p[1], p[2]) + p[3];
    out[c] = clamp_i8(rounding_shift(scaled, kStepBits), -128, 127);
  }
}

}  // namespace tnpu
