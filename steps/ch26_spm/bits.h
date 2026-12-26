// bits.h - Reads and writes a few bits of a wide signal.
//
// Verilator stores up to 64 bits in one integer, and longer signals in an array of 32-bit words.
#pragma once

#include <cstdint>
#include <type_traits>

namespace tnpu {

// Bits first .. first + count - 1, count <= 64.
template <class Signal>
uint64_t get_bits(const Signal& signal, int first, int count) {
  uint64_t value = 0;
  if constexpr (std::is_integral_v<Signal>) {
    value = static_cast<uint64_t>(signal) >> first;
  } else {
    // The three words that these bits can touch.
    int word = first / 32, shift = first % 32, words = (first + count + 31) / 32;
    value = static_cast<uint64_t>(signal[word]) >> shift;
    if (word + 1 < words) value |= static_cast<uint64_t>(signal[word + 1]) << (32 - shift);
    if (word + 2 < words && shift > 0) value |= static_cast<uint64_t>(signal[word + 2]) << (64 - shift);
  }
  return count == 64 ? value : value & ((uint64_t{1} << count) - 1);
}

template <class Signal>
void set_bits(Signal& signal, int first, int count, uint64_t value) {
  uint64_t ones = count == 64 ? ~uint64_t{0} : (uint64_t{1} << count) - 1;
  value &= ones;
  if constexpr (std::is_integral_v<Signal>) {
    uint64_t kept = static_cast<uint64_t>(signal) & ~(ones << first);
    signal = static_cast<Signal>(kept | value << first);
  } else {
    for (int done = 0; done < count;) {
      int at = first + done, shift = at % 32;
      int part = 32 - shift < count - done ? 32 - shift : count - done;
      uint32_t mask = part == 32 ? ~0u : ((1u << part) - 1) << shift;
      signal[at / 32] = (signal[at / 32] & ~mask) | (static_cast<uint32_t>(value >> done) << shift & mask);
      done += part;
    }
  }
}

}  // namespace tnpu
