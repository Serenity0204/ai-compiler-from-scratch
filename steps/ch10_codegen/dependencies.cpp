#include "ch10_codegen/dependencies.h"

#include "ch06_simulator/simulator.h"  // memory_accesses(), conflicts()

namespace tnpu {

std::vector<std::vector<int>> build_dependencies(const std::vector<Instr>& program) {
  std::vector<std::vector<MemRange>> access;
  for (const Instr& in : program) access.push_back(memory_accesses(in));
  std::vector<std::vector<int>> deps(program.size());
  for (size_t j = 0; j < program.size(); j++) {
    for (size_t i = 0; i < j; i++) {
      if (conflicts(access[i], access[j])) deps[j].push_back(static_cast<int>(i));
    }
  }
  return deps;
}

}  // namespace tnpu
