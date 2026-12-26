// dependencies.h - Finds which instructions must wait for which (RAW, WAR, WAW).
#pragma once

#include <vector>

#include "ch06_simulator/isa.h"

namespace tnpu {

// deps[j] = earlier instructions i that must finish before j starts.
std::vector<std::vector<int>> build_dependencies(const std::vector<Instr>& program);

// The same, without most of the dependencies that follow from others: if c waits for b, and b for a,
// then nobody needs to know that c also waits for a. Much faster for large programs, see
// ch21_gpt2/nearest_dependencies.cpp.
std::vector<std::vector<int>> nearest_dependencies(const std::vector<Instr>& program);

}  // namespace tnpu
