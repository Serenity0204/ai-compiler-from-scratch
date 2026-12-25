// codegen.h - Turns tiling plans into TinyNPU instructions.
#pragma once

#include <map>
#include <vector>

#include "ch09_tiling/tiling.h"

namespace tnpu {

// Where everything lives in DRAM.
struct DramLayout {
  std::map<int, int64_t> value;   // value id -> address (activations and weights)
  std::map<int, int64_t> params;  // node id -> address of its {bias, mult, shift} table
};

// Packs all weights and requantization tables into one byte array that will be placed at
// DRAM address 0, and records their addresses.
std::vector<int8_t> layout_constants(const Graph& g, const std::vector<Group>& groups,
                                     DramLayout& layout);

// Emits the instructions of one group, tile by tile, in the obvious order:
// load, compute, store. No synchronization yet: that is the scheduler's job.
// With `mirror` the scratchpad is filled from the top instead of from the bottom.
std::vector<Instr> generate_group(const Graph& g, const Group& group, const TilingPlan& plan,
                                  const DramLayout& layout, const HwConfig& hw, bool mirror);

}  // namespace tnpu
