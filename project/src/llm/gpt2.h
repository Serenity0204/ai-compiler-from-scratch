// gpt2.h - Where the files of GPT-2 are, and the chip we run it on.
#pragma once

#include <cstdlib>
#include <fstream>
#include <string>

#include "hardware/isa.h"

namespace tnpu {

inline std::string gpt2_file(const std::string& name) { return "models/gpt2/" + name; }

// The weights are too large for the repository. See scripts/download_gpt2.py. (ctest sets TNPU_SKIP_GPT2, so
// that the tests are fast and do the same on every computer.)
inline bool have_gpt2() {
  if (std::getenv("TNPU_SKIP_GPT2") != nullptr) return false;
  return std::ifstream(gpt2_file("gpt2.tgpt")).good() && std::ifstream(gpt2_file("wikitext_test.txt")).good();
}

// The same architecture as before, only larger: a compiler for one chip should work for the next.
inline HwConfig large_chip() {
  HwConfig hw;
  hw.mxu_rows = hw.mxu_cols = 64;
  hw.vpu_lanes = 64;
  hw.spm_bytes = 1024 * 1024;
  hw.dram_bytes_per_cycle = 64;
  return hw;
}

}  // namespace tnpu
