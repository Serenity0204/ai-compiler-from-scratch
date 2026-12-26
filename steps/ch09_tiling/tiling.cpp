#include "ch09_tiling/tiling.h"

#include <algorithm>
#include <map>
#include <sstream>
#include <tuple>

#include "ch08_memory/memory_planner.h"

namespace tnpu {

Hwc hwc_of(const Shape& s) {
  if (s.size() == 2) return {s[0], 1, s[1]};
  check(s.size() >= 3 && s.size() <= 4 && s[0] == 1, "unsupported activation shape " + shape_str(s));
  if (s.size() == 3) return {s[1], 1, s[2]};  // a sequence: one row per token
  return {s[1], s[2], s[3]};
}

static bool uses_mxu(OpKind op) {
  return op == OpKind::Conv2D || op == OpKind::Gemm || op == OpKind::MatMul;
}

static bool is_window(OpKind op) {
  return op == OpKind::Conv2D || op == OpKind::MaxPool || op == OpKind::AvgPool;
}

static int kernel_of(const Graph& g, const Node& n) {
  if (n.op == OpKind::Conv2D) return g.values[n.inputs[1]].shape[1];  // weight is [O, H, W, I]
  if (n.op == OpKind::MaxPool || n.op == OpKind::AvgPool) return n.attrs.kernel;
  return 1;
}

// Ops that read a table prepared by the compiler: always the second input of the node.
static bool uses_table(OpKind op) {
  return op == OpKind::CausalSoftmax || op == OpKind::Gelu || op == OpKind::LayerNorm;
}

// Ops that mix all numbers of a row, so that the row must not be cut.
static bool needs_whole_rows(OpKind op) { return op == OpKind::CausalSoftmax || op == OpKind::LayerNorm; }

bool is_fused_relu(const Graph& g, const Group& group, size_t k) {
  if (k == 0 || g.nodes[group.nodes[k]].op != OpKind::Relu) return false;
  OpKind prev = g.nodes[group.nodes[k - 1]].op;
  return uses_mxu(prev) || prev == OpKind::Add;
}

// ---------------------------------------------------------------- shape arithmetic

void input_rows(int o0, int o1, int kernel, int stride, int pad, int in_height, int& i0, int& i1,
                int& pad_top) {
  int first = o0 * stride - pad;                 // may be negative: that part is padding
  int last = (o1 - 1) * stride - pad + kernel;   // one past the last row; may exceed the input
  i0 = std::max(first, 0);
  i1 = std::min(last, in_height);
  pad_top = i0 - first;
}

// Walks the chain from the last op back to the first and works out what each op must read.
static std::vector<NodeTile> propagate_back(const Graph& g, const Group& group, Region out) {
  std::vector<NodeTile> tiles(group.nodes.size());
  for (int k = static_cast<int>(group.nodes.size()) - 1; k >= 0; k--) {
    const Node& n = g.nodes[group.nodes[k]];
    NodeTile& t = tiles[k];
    t.out = out;
    t.in = out;  // correct for element-wise ops
    if (is_window(n.op)) {
      Hwc in = hwc_of(g.values[n.inputs[0]].shape);
      input_rows(out.h0, out.h1, kernel_of(g, n), n.attrs.stride, n.attrs.pad, in.h, t.in.h0,
                 t.in.h1, t.pad_top);
      if (n.op == OpKind::Conv2D) {  // every output channel needs all input channels
        t.in.c0 = 0;
        t.in.c1 = in.c;
      }
    }
    if (n.op == OpKind::MatMul || needs_whole_rows(n.op)) {
      t.in.c0 = 0;
      t.in.c1 = hwc_of(g.values[n.inputs[0]].shape).c;
    }
    if (n.op == OpKind::Gemm) {
      t.in = {0, 1, 0, static_cast<int>(num_elements(g.values[n.inputs[0]].shape))};
    }
    out = t.in;  // what this op reads is what the previous op has to produce
  }
  return tiles;
}

// ---------------------------------------------------------------- instruction shapes

Instr dma_shape(bool load, const Hwc& full, const Region& r, int stride) {
  Instr in;
  in.op = load ? Opcode::DmaLoad : Opcode::DmaStore;
  int rows = r.h1 - r.h0, channels = r.c1 - r.c0;
  if (stride == 0) stride = full.w * full.c;
  check(full.w == 1 || stride == full.w * full.c, "views of images are not supported");
  if (channels * full.w == stride || (rows == 1 && channels == full.c)) {  // full rows are contiguous in DRAM: one big block
    in.rows = 1;
    in.row_bytes = rows * full.w * full.c;
    in.dram_stride = in.row_bytes;
  } else {  // a slice of the channels: one small piece per pixel
    in.rows = rows * full.w;
    in.row_bytes = channels;
    in.dram_stride = full.w == 1 ? stride : full.c;
  }
  return in;
}

Instr weight_shape(const Graph& g, const SpmBuffer& b) {
  Instr in;
  in.op = Opcode::DmaLoad;
  in.rows = 1;
  in.row_bytes = static_cast<int32_t>(b.bytes);
  int stride = b.value >= 0 ? g.values[b.value].view_stride : 0;
  int count = b.region.c1 - b.region.c0;
  if (stride != 0 && stride != b.bytes / count) {  // one head of a wider matrix
    in.rows = count;
    in.row_bytes = static_cast<int32_t>(b.bytes / count);
  }
  in.dram_stride = in.rows == 1 ? in.row_bytes : stride;
  return in;
}

Instr compute_shape(const Graph& g, const Group& group, size_t k, const NodeTile& t) {
  const Node& n = g.nodes[group.nodes[k]];
  Hwc in = hwc_of(g.values[n.inputs[0]].shape);
  Hwc out = hwc_of(g.values[n.output].shape);
  if (n.op == OpKind::Gemm) in = {1, 1, t.in.c1};

  Instr i;
  switch (n.op) {
    case OpKind::Conv2D:
    case OpKind::Gemm:
    case OpKind::MatMul: i.op = Opcode::Conv; break;  // both are 1x1 convolutions
    case OpKind::Add: i.op = Opcode::VecAdd; i.per_channel = n.attrs.shift.size() > 1; break;
    case OpKind::Relu: i.op = Opcode::VecRelu; break;
    case OpKind::MaxPool: i.op = Opcode::VecMaxPool; break;
    case OpKind::AvgPool: i.op = Opcode::VecAvgPool; break;
    case OpKind::CausalSoftmax: i.op = Opcode::VecSoftmax; break;
    case OpKind::Gelu: i.op = Opcode::VecLookup; break;
    case OpKind::LayerNorm: i.op = Opcode::VecLayerNorm; break;
    default: check(false, std::string("no TinyNPU instruction for ") + op_name(n.op));
  }
  i.in_h = t.in.h1 - t.in.h0;
  i.in_w = in.w;
  i.in_c = t.in.c1 - t.in.c0;
  i.out_h = t.out.h1 - t.out.h0;
  i.out_w = out.w;
  i.out_c = t.out.c1 - t.out.c0;
  if (is_window(n.op)) {
    i.kernel = kernel_of(g, n);
    i.stride = n.attrs.stride;
    i.pad_top = t.pad_top;
    i.pad_left = n.attrs.pad;
  }
  if (n.op == OpKind::CausalSoftmax) i.valid = t.out.h0 + 1;  // row t sees the columns 0..t
  if (k + 1 < group.nodes.size() && is_fused_relu(g, group, k + 1)) i.clamp_min = 0;
  return i;
}

// ---------------------------------------------------------------- building a plan

TilingPlan build_tiling(const Graph& g, const Group& group, const HwConfig& hw, int tile_h,
                        int tile_c, bool channels_outer, bool double_buffer) {
  TilingPlan plan;
  plan.tile_h = tile_h;
  plan.tile_c = tile_c;
  plan.channels_outer = channels_outer;
  Hwc full = hwc_of(g.values[group_output(g, group)].shape);

  // Step 1: cut the final output into regions, in the chosen loop order.
  std::vector<Region> regions;
  if (channels_outer) {
    for (int c = 0; c < full.c; c += tile_c)
      for (int h = 0; h < full.h; h += tile_h)
        regions.push_back({h, std::min(h + tile_h, full.h), c, std::min(c + tile_c, full.c)});
  } else {
    for (int h = 0; h < full.h; h += tile_h)
      for (int c = 0; c < full.c; c += tile_c)
        regions.push_back({h, std::min(h + tile_h, full.h), c, std::min(c + tile_c, full.c)});
  }

  // Step 2: list the scratchpad buffers each tile needs. A buffer that was loaded for the
  // previous tile and holds exactly the data we want is kept instead of loaded again.
  using Key = std::tuple<int, int, int, int, int, int, int>;
  std::map<Key, std::pair<int, int>> loaded;  // what -> (buffer index, tile that last used it)
  int extra = double_buffer ? 1 : 0;  // keep buffers one tile longer: see ch09_tiling/README.md
  int tile_index = 0;

  auto new_buffer = [&](BufferKind kind, int value, int node, const Region& r, int64_t bytes) {
    SpmBuffer b;
    b.kind = kind;
    b.value = value;
    b.node = node;
    b.region = r;
    b.bytes = bytes;
    b.first_tile = tile_index;
    b.last_tile = tile_index + extra;
    plan.buffers.push_back(b);
    return static_cast<int>(plan.buffers.size()) - 1;
  };
  auto load_buffer = [&](BufferKind kind, int value, int node, const Region& r, int64_t bytes) {
    Key key(static_cast<int>(kind), value, node, r.h0, r.h1, r.c0, r.c1);
    auto it = loaded.find(key);
    if (it != loaded.end() && it->second.second == tile_index - 1) {
      it->second.second = tile_index;
      plan.buffers[it->second.first].last_tile = tile_index + extra;
      return it->second.first;
    }
    int id = new_buffer(kind, value, node, r, bytes);
    loaded[key] = {id, tile_index};
    return id;
  };

  for (const Region& region : regions) {
    Tile tile;
    tile.nodes = propagate_back(g, group, region);
    size_t count = group.nodes.size();
    tile.output.assign(count, -1);
    tile.operand.assign(count, -1);
    tile.weight.assign(count, -1);
    tile.params.assign(count, -1);

    int chain_value = -1;
    int chain_buffer = -1;
    for (size_t k = 0; k < count; k++) {
      int node_id = group.nodes[k];
      const Node& n = g.nodes[node_id];
      const NodeTile& t = tile.nodes[k];
      Instr shape = compute_shape(g, group, k, t);
      if (k == 0) {
        chain_value = n.inputs[0];
        int64_t bytes = int64_t{shape.in_h} * shape.in_w * shape.in_c;
        chain_buffer = load_buffer(BufferKind::Input, chain_value, -1, t.in, bytes);
        tile.input = chain_buffer;
      }
      int64_t out_bytes = int64_t{shape.out_h} * shape.out_w * shape.out_c;
      if (uses_mxu(n.op)) {
        Region channels = {0, 0, t.out.c0, t.out.c1};
        int64_t w_bytes = int64_t{shape.out_c} * shape.kernel * shape.kernel * shape.in_c;
        tile.weight[k] = load_buffer(BufferKind::Weight, n.inputs[1], node_id, channels, w_bytes);
        tile.params[k] = load_buffer(BufferKind::Params, -1, node_id, channels, int64_t{12} * shape.out_c);
      }
      if (uses_table(n.op)) {
        int64_t bytes = g.values[n.inputs[1]].data.bytes();
        tile.params[k] = load_buffer(BufferKind::Params, -1, node_id, {0, 0, 0, 1}, bytes);
      }
      if (n.op == OpKind::Add) {
        int other = n.inputs[0] == chain_value ? n.inputs[1] : n.inputs[0];
        tile.operand[k] = load_buffer(BufferKind::Operand, other, -1, t.out, out_bytes);
        if (n.attrs.shift.size() > 1) {  // one entry per channel (chapter 22)
          tile.params[k] = load_buffer(BufferKind::Params, -1, node_id, {0, 0, t.out.c0, t.out.c1}, int64_t{12} * shape.out_c);
        }
      }
      // Element-wise ops overwrite their input; the others need a new buffer.
      bool in_place = n.op == OpKind::Relu || n.op == OpKind::Add || uses_table(n.op);
      if (!in_place) chain_buffer = new_buffer(BufferKind::Temp, n.output, node_id, t.out, out_bytes);
      tile.output[k] = chain_buffer;
      chain_value = n.output;
    }
    plan.tiles.push_back(tile);
    tile_index++;
  }

  // Step 3: assign scratchpad addresses with the memory planner (time unit = tile).
  std::vector<MemBlock> blocks;
  for (const SpmBuffer& b : plan.buffers) blocks.push_back({"", b.bytes, b.first_tile, b.last_tile, -1});
  plan.spm_bytes = plan_memory(blocks, MemStrategy::GreedyBySize);
  for (size_t i = 0; i < blocks.size(); i++) plan.buffers[i].offset = blocks[i].offset;

  // Step 4: estimate the cost by adding up the work of each engine.
  int64_t work[kNumEngines] = {0, 0, 0};
  int out_stride = g.values[group_output(g, group)].view_stride;
  for (const SpmBuffer& b : plan.buffers) {
    if (b.kind == BufferKind::Temp) continue;
    Instr dma;
    if (b.kind == BufferKind::Weight || b.kind == BufferKind::Params) {
      dma = weight_shape(g, b);
    } else {
      bool flat = g.nodes[group.nodes[0]].op == OpKind::Gemm && b.kind == BufferKind::Input;
      Hwc shape = flat ? Hwc{1, 1, b.region.c1} : hwc_of(g.values[b.value].shape);
      dma = dma_shape(true, shape, b.region, g.values[b.value].view_stride);
    }
    work[DMA] += instr_cycles(hw, dma);
  }
  for (size_t i = 0; i < plan.tiles.size(); i++) {
    work[DMA] += instr_cycles(hw, dma_shape(false, full, regions[i], out_stride));
    for (size_t k = 0; k < group.nodes.size(); k++) {
      if (is_fused_relu(g, group, k)) continue;
      Instr in = compute_shape(g, group, k, plan.tiles[i].nodes[k]);
      work[engine_of(in.op)] += instr_cycles(hw, in);
    }
  }
  int64_t sum = work[DMA] + work[MXU] + work[VPU];
  int64_t longest = std::max(work[DMA], std::max(work[MXU], work[VPU]));
  // Overlapped execution is limited by the busiest engine, plus one tile to fill the pipeline.
  plan.estimated_cycles =
      double_buffer ? std::min(sum, longest + sum / static_cast<int64_t>(plan.tiles.size())) : sum;
  return plan;
}

std::string tiling_key(const Graph& g, const Group& group) {
  std::ostringstream key;
  auto add_value = [&](int id) { key << shape_str(g.values[id].shape) << "/" << g.values[id].view_stride << " "; };
  for (int id : group.nodes) {
    const Node& n = g.nodes[id];
    key << op_name(n.op) << " " << n.attrs.kernel << " " << n.attrs.stride << " " << n.attrs.pad << " ";
    key << (n.op == OpKind::Add && n.attrs.shift.size() > 1 ? "table " : "");
    for (int in : n.inputs) add_value(in);
    add_value(n.output);
  }
  return key.str();
}

bool choose_tiling(const Graph& g, const Group& group, const HwConfig& hw, bool double_buffer,
                   TilingPlan& best) {
  Hwc full = hwc_of(g.values[group_output(g, group)].shape);

  // Channels are cut in multiples of the array width: anything else wastes columns.
  // Smaller pieces are only a last resort for layers that would not fit otherwise.
  // Cutting channels makes sense only when weights are involved, and a softmax needs whole rows.
  std::vector<int> c_sizes = {full.c};
  bool whole_rows = false;
  for (int id : group.nodes) whole_rows = whole_rows || needs_whole_rows(g.nodes[id].op);
  if (uses_mxu(g.nodes[group.nodes[0]].op) && !whole_rows) {
    for (int c = (full.c - 1) / hw.mxu_cols * hw.mxu_cols; c > 0; c -= hw.mxu_cols) c_sizes.push_back(c);
    for (int c = hw.mxu_cols / 2; c > 0; c /= 2) {
      if (c < full.c) c_sizes.push_back(c);
    }
  }
  std::vector<int> h_sizes;
  for (int pieces = 1; pieces <= full.h; pieces++) {
    int h = (full.h + pieces - 1) / pieces;
    if (h_sizes.empty() || h_sizes.back() != h) h_sizes.push_back(h);
  }

  bool found = false;
  // Whatever the tiles look like, all weights must be loaded and the whole result must be stored.
  int64_t bytes = int64_t{full.h} * full.w * full.c;
  int64_t multiplications = 0;      // of the first layer
  int64_t weights_per_channel = 0;  // of the largest layer whose channels are cut the same way
  for (int id : group.nodes) {
    const Node& n = g.nodes[id];
    if (uses_mxu(n.op) && g.values[n.inputs[1]].is_const) {
      const Tensor& w = g.values[n.inputs[1]].data;
      bytes += w.size();
      if (id == group.nodes[0]) {
        Hwc out = hwc_of(g.values[n.output].shape);
        multiplications = w.size() * out.h * out.w;
      }
      if (id == group.nodes[0] && w.shape[0] == full.c) weights_per_channel = w.size() / full.c;
    }
  }
  int64_t transfers = bytes / hw.dram_bytes_per_cycle;
  int64_t products = multiplications / (int64_t{hw.mxu_rows} * hw.mxu_cols);
  for (int c : c_sizes) {
    if (found && c < hw.mxu_cols) break;  // no need for the last resort
    for (int h : h_sizes) {
      // Large models have thousands of candidates (chapter 21). Two cheap tests avoid most of the
      // work: weights and results that do not fit, and so many tiles that one engine alone takes too long
      // (every tile starts the DMA at least once, and the MXU too if there is a matrix product).
      if (int64_t{h} * full.w * c + weights_per_channel * c > hw.spm_bytes) continue;
      int64_t tiles = int64_t{(full.h + h - 1) / h} * ((full.c + c - 1) / c);
      if (found && transfers + tiles * hw.dma_startup >= best.estimated_cycles) continue;
      if (products > 0 && found && products + tiles * hw.mxu_startup >= best.estimated_cycles) continue;
      for (bool channels_outer : {true, false}) {
        TilingPlan plan = build_tiling(g, group, hw, h, c, channels_outer, double_buffer);
        if (plan.spm_bytes > hw.spm_bytes) continue;
        if (!found || plan.estimated_cycles < best.estimated_cycles) best = plan;
        found = true;
      }
    }
  }
  return found;
}

}  // namespace tnpu
