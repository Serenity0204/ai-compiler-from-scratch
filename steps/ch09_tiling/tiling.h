// tiling.h - Cuts a group into pieces ("tiles") that fit into the scratchpad.
#pragma once

#include <string>
#include <vector>

#include "ch07_fusion/fusion.h"
#include "ch01_graph/graph.h"
#include "ch06_simulator/isa.h"

namespace tnpu {

// Height x width x channels of an activation. A [1, N] vector is viewed as 1 x 1 x N, and a
// sequence [1, tokens, features] as tokens x 1 x features.
struct Hwc {
  int h = 1, w = 1, c = 1;
};
Hwc hwc_of(const Shape& shape);

// A box inside an activation. The width is never cut, so it is always complete.
struct Region {
  int h0 = 0, h1 = 0;  // rows [h0, h1)
  int c0 = 0, c1 = 0;  // channels [c0, c1)
};

// What one op of the chain has to do for one tile.
struct NodeTile {
  Region in;        // piece of the chain input it reads
  Region out;       // piece of its output it produces
  int pad_top = 0;  // rows of real zero padding above `in`
};

enum class BufferKind { Input, Operand, Weight, Params, Temp };

// A buffer in the scratchpad.
struct SpmBuffer {
  BufferKind kind = BufferKind::Temp;
  int value = -1;    // Input / Operand / Weight: which value is loaded
  int node = -1;     // Weight / Params: which node it belongs to
  Region region;     // Weight / Params: only c0, c1 are used (output channels)
  int64_t bytes = 0;
  int first_tile = 0, last_tile = 0;  // lifetime
  int64_t offset = -1;
};

struct Tile {
  std::vector<NodeTile> nodes;  // one per op of the chain
  // Indices into TilingPlan::buffers. -1 = not needed.
  int input = -1;
  std::vector<int> output;   // per op: where its result goes
  std::vector<int> operand;  // per op: second operand of Add
  std::vector<int> weight;   // per op
  std::vector<int> params;   // per op
};

struct TilingPlan {
  int tile_h = 0;                // output rows per tile
  int tile_c = 0;                // output channels per tile
  bool channels_outer = true;    // loop order: for c { for h {} } or for h { for c {} }
  std::vector<Tile> tiles;       // in execution order
  std::vector<SpmBuffer> buffers;
  int64_t spm_bytes = 0;         // scratchpad space needed
  int64_t estimated_cycles = 0;
};

// Rows of the input that a window op needs in order to produce output rows [o0, o1).
void input_rows(int o0, int o1, int kernel, int stride, int pad, int in_height, int& i0, int& i1,
                int& pad_top);

// Builds the plan for one specific choice of tile size and loop order.
TilingPlan build_tiling(const Graph& g, const Group& group, const HwConfig& hw, int tile_h,
                        int tile_c, bool channels_outer, bool double_buffer);

// Tries all sizes and orders and keeps the one with the lowest estimated cost.
// Returns false if nothing fits into the scratchpad.
bool choose_tiling(const Graph& g, const Group& group, const HwConfig& hw, bool double_buffer,
                   TilingPlan& best);

// Two groups with the same key have the same best tiling. The 12 layers of GPT-2 are all alike, so
// the compiler searches only once (chapter 21).
std::string tiling_key(const Graph& g, const Group& group);

// True if ops[k] of the group is a Relu that the previous instruction does for free.
bool is_fused_relu(const Graph& g, const Group& group, size_t k);

// Instructions with all shapes filled in, but without addresses. Shared with codegen.
// `stride`: bytes from one row to the next in DRAM, 0 if rows are contiguous (views, chapter 19).
Instr dma_shape(bool load, const Hwc& full, const Region& region, int stride = 0);
// The rows [c0, c1) of a weight matrix or, in MatMul, of the second operand.
Instr weight_shape(const Graph& g, const SpmBuffer& b);
Instr compute_shape(const Graph& g, const Group& group, size_t k, const NodeTile& t);

}  // namespace tnpu
