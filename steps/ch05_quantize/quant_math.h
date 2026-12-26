// quant_math.h - Fixed-point arithmetic shared by the int8 interpreter and the simulator.
// Both must round in exactly the same way, otherwise they could not be bit-exact.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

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

// Integer softmax of one row, implemented in softmax_i8.cpp (chapter 18).
// exp_table[d] = exp(-scale * d) for the 256 possible differences d between two int8 numbers.
// Only the first `valid` inputs count, the other outputs are 0. The output scale is 1/127.
const int kExpTableSize = 256;
std::vector<int32_t> make_exp_table(float scale);
void softmax_row_i8(const int8_t* x, int n, int valid, const int32_t* exp_table, int8_t* out);

// Integer LayerNorm of one row, implemented in layer_norm_i8.cpp (chapter 18). `table` holds
// everything that is known at compile time, see make_layer_norm_table().
const int kLayerNormHeader = 4;      // int32 words before the entries of the channels
const int kLayerNormWords = 4;       // int32 words per channel: {weight, mult, shift, bias}
const int kNormBits = 16;            // fractional bits of the normalized numbers
const int kStepBits = 8;             // fractional bits of the result, before the last rounding
std::vector<int32_t> make_layer_norm_table(const std::vector<float>& gain, const std::vector<float>& shift,
                                           float eps, const std::vector<float>& scale_in,
                                           const std::vector<float>& scale_out);
void layer_norm_row_i8(const int8_t* x, int n, const int32_t* table, int8_t* out);

}  // namespace tnpu
