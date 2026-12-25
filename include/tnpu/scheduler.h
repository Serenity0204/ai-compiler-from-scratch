// scheduler.h - Scheduling at two levels.
//   Graph level:       in which order do the groups run?       Goal: lower peak memory.
//   Instruction level: in which order are instructions issued? Goal: keep all engines busy.
#pragma once

#include <map>
#include <vector>

#include "tnpu/isa.h"

namespace tnpu {

// ---------------------------------------------------------------- graph level

struct OrderTask {
  std::vector<int> inputs;  // value ids
  int output = -1;          // value id
};

// Peak number of bytes alive when the tasks run in the given order. Values in `keep`
// stay alive until the end.
int64_t peak_memory(const std::vector<OrderTask>& tasks, const std::map<int, int64_t>& size,
                    const std::vector<int>& keep, const std::vector<int>& order);

// Finds an order with a low peak: optimal for up to 16 tasks (dynamic programming),
// greedy beyond that. Returns task indices.
std::vector<int> order_for_memory(const std::vector<OrderTask>& tasks,
                                  const std::map<int, int64_t>& size, const std::vector<int>& keep);

// ---------------------------------------------------------------- instruction level

enum class SchedMode {
  Serial,   // one instruction at a time, engines never overlap
  InOrder,  // engines overlap where dependencies allow; order as generated
  List      // list scheduling: instructions are also reordered
};
const char* sched_mode_name(SchedMode m);

// deps[j] = earlier instructions i that must finish before j starts.
std::vector<std::vector<int>> build_dependencies(const std::vector<Instr>& program);

// Fills in the wait[] fields, leaving out the ones already implied by others.
// Returns {number of waits needed naively, number of waits actually emitted}.
std::pair<int, int> insert_waits(std::vector<Instr>& program);

// Reorders (for List) and synchronizes the program.
std::vector<Instr> schedule_instructions(const HwConfig& hw, const std::vector<Instr>& program,
                                         SchedMode mode);

}  // namespace tnpu
