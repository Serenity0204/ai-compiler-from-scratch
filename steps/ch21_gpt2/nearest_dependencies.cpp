// Dependency analysis for programs with tens of thousands of instructions.
#include <algorithm>
#include <unordered_map>

#include "ch10_codegen/dependencies.h"
#include "ch06_simulator/simulator.h"  // memory_accesses()

namespace tnpu {

// Memory is divided into small blocks, and every block remembers who used it. An instruction only
// has to look at the blocks it touches.
std::vector<std::vector<int>> nearest_dependencies(const std::vector<Instr>& program) {
  struct User {
    int instr;
    MemRange range;
  };
  const int64_t kSpmBlock = 1024, kDramBlock = 64 * 1024;
  std::unordered_map<int64_t, std::vector<User>> blocks[2];  // DRAM and scratchpad

  std::vector<std::vector<int>> deps(program.size());
  for (size_t j = 0; j < program.size(); j++) {
    std::vector<int>& found = deps[j];
    std::vector<MemRange> access = memory_accesses(program[j]);
    for (int step = 0; step < 2; step++) {  // first look at all ranges, then add them
      for (const MemRange& r : access) {
        if (r.begin >= r.end) continue;
        int64_t size = r.in_spm ? kSpmBlock : kDramBlock;
        for (int64_t b = r.begin / size; b <= (r.end - 1) / size; b++) {
          std::vector<User>& users = blocks[r.in_spm][b];
          if (step == 0) {
            for (const User& u : users) {
              bool overlap = u.range.begin < r.end && r.begin < u.range.end;
              if (overlap && (u.range.is_write || r.is_write)) found.push_back(u.instr);
            }
            continue;
          }
          if (r.is_write) {
            // Whoever comes later and conflicts with an old user inside [r.begin, r.end) also
            // conflicts with this write. It will wait for us, and we wait for the old user.
            int64_t first = std::max(r.begin, b * size), last = std::min(r.end, (b + 1) * size);
            auto hidden = [&](const User& u) {
              return std::max(u.range.begin, b * size) >= first && std::min(u.range.end, (b + 1) * size) <= last;
            };
            users.erase(std::remove_if(users.begin(), users.end(), hidden), users.end());
          }
          users.push_back({static_cast<int>(j), r});
        }
      }
    }
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());
  }
  return deps;
}

}  // namespace tnpu
