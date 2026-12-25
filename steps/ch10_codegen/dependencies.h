// dependencies.h - Finds which instructions must wait for which (RAW, WAR, WAW).
#pragma once

#include <vector>

#include "ch06_simulator/isa.h"

namespace tnpu {

// deps[j] = earlier instructions i that must finish before j starts.
std::vector<std::vector<int>> build_dependencies(const std::vector<Instr>& program);

}  // namespace tnpu
