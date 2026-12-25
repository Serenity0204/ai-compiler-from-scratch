// quant_math.h - Fixed-point arithmetic shared by the int8 interpreter and the simulator.
// Both must round in exactly the same way, otherwise they could not be bit-exact.
#pragma once

#include <algorithm>
#include <cstdint>

namespace tnpu {

inline int8_t clamp_i8(int64_t v, int lo, int hi) {
  return static_cast<int8_t>(std::min<int64_t>(std::max<int64_t>(v, lo), hi));
}

// round(x / 2^shift), ties toward +infinity. shift must be >= 1.
inline int64_t rounding_shift(int64_t x, int shift) {
  return (x + (int64_t{1} << (shift - 1))) >> shift;
}

// Computes round(acc * mult * 2^-shift) with integers only: this is "requantization".
inline int64_t requantize(int32_t acc, int32_t mult, int shift) {
  return rounding_shift(static_cast<int64_t>(acc) * mult, shift);
}

// Finds integers so that real ~= mult * 2^-shift. mult keeps 31 significant bits.
void to_fixed_point(double real, int32_t& mult, int32_t& shift);

// Same, but for two numbers that must share one shift (needed by quantized Add).
void to_fixed_point_pair(double a, double b, int32_t& mult_a, int32_t& mult_b, int32_t& shift);

}  // namespace tnpu
