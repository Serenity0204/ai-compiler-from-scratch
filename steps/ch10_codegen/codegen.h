// codegen.h - Turns tiling plans into TinyNPU instructions.
#pragma once

#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

#include "ch09_tiling/tiling.h"

namespace tnpu {

// Where everything lives in DRAM.
struct DramLayout {
  std::map<int, int64_t> value;   // value id -> address (activations and weights)
  std::map<int, int64_t> params;  // node id -> address of its {bias, mult, shift} table
};

// All weights and tables, in one byte array that will be placed at DRAM address 0.
class ConstantPool {
 public:
  // Returns the address. Data that is already in the pool is not stored a second time: with a KV
  // cache (chapter 20) two programs use the same weights.
  int64_t add(const void* data, int64_t bytes);
  const std::vector<int8_t>& bytes() const { return bytes_; }

 private:
  struct Block {
    int64_t address, size;
  };
  std::vector<int8_t> bytes_;
  std::unordered_multimap<uint64_t, Block> by_hash_;
};

// Puts all weights and requantization tables into the pool, and records their addresses.
void layout_constants(const Graph& g, const std::vector<Group>& groups, DramLayout& layout, ConstantPool& pool);

// Emits the instructions of one group, tile by tile, in the obvious order:
// load, compute, store. No synchronization yet: that is the scheduler's job.
// With `mirror` the scratchpad is filled from the top instead of from the bottom.
std::vector<Instr> generate_group(const Graph& g, const Group& group, const TilingPlan& plan,
                                  const DramLayout& layout, const HwConfig& hw, bool mirror);

}  // namespace tnpu
