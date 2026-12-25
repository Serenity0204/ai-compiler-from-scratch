// memory_planner.h - Static memory planning: gives every buffer a fixed address such that
// buffers that are alive at the same time never overlap.
//
// Used twice: for activations in DRAM (time unit = group) and for tiles in the scratchpad
// (time unit = tile).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tnpu {

struct MemBlock {
  std::string name;
  int64_t size = 0;
  int first = 0;        // first time step at which the block is alive
  int last = 0;         // last time step at which it is alive (inclusive)
  int64_t offset = -1;  // result of planning
};

enum class MemStrategy {
  Naive,       // every block gets its own space, nothing is reused
  FirstFit,    // in order of allocation time: lowest free gap
  GreedyBySize // big blocks first, small ones fill the gaps
};
const char* strategy_name(MemStrategy s);

// Fills in block.offset for all blocks and returns the total size needed.
int64_t plan_memory(std::vector<MemBlock>& blocks, MemStrategy strategy, int64_t alignment = 16);

// No plan can be smaller than this: the largest sum of sizes alive at one moment.
int64_t memory_lower_bound(const std::vector<MemBlock>& blocks, int64_t alignment = 16);

// Throws if two blocks overlap both in time and in space.
void verify_memory_plan(const std::vector<MemBlock>& blocks);

}  // namespace tnpu
