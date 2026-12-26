#include "ch10_codegen/codegen.h"

#include <cstring>

#include "ch08_memory/views.h"

namespace tnpu {

std::vector<int8_t> layout_constants(const Graph& g, const std::vector<Group>& groups,
                                     DramLayout& layout) {
  std::vector<int8_t> bytes;
  auto align = [&] { bytes.resize((bytes.size() + 15) / 16 * 16, 0); };

  for (const Group& group : groups) {
    for (int id : group.nodes) {
      const Node& n = g.nodes[id];
      if (n.op == OpKind::CausalSoftmax || n.op == OpKind::Gelu || n.op == OpKind::LayerNorm) {
        // Its parameters are a table that quantization has prepared.
        const Tensor& table = g.values[n.inputs[1]].data;
        layout.params[id] = static_cast<int64_t>(bytes.size());
        bytes.resize(bytes.size() + table.bytes());
        const void* data = table.dtype == DType::I8 ? static_cast<const void*>(table.i8.data()) : table.i32.data();
        std::memcpy(&bytes[layout.params[id]], data, table.bytes());
        align();
      }
      if (n.op != OpKind::Conv2D && n.op != OpKind::Gemm && n.op != OpKind::MatMul) continue;
      // Weights: [out_channels, ...], so one output channel is one contiguous piece.
      for (int input : {n.inputs[0], n.inputs[1]}) {
        if (!g.values[input].is_const || layout.value.count(input) > 0) continue;
        const Tensor& w = g.values[input].data;
        layout.value[input] = static_cast<int64_t>(bytes.size());
        bytes.insert(bytes.end(), w.i8.begin(), w.i8.end());
        align();
      }
      // Table with 12 bytes per output channel.
      layout.params[id] = static_cast<int64_t>(bytes.size());
      for (size_t c = 0; c < n.attrs.mult.size(); c++) {
        int32_t bias = n.inputs.size() > 2 ? g.values[n.inputs[2]].data.i32[c] : 0;
        int32_t entry[3] = {bias, n.attrs.mult[c], n.attrs.shift[c]};
        int8_t raw[12];
        std::memcpy(raw, entry, 12);
        bytes.insert(bytes.end(), raw, raw + 12);
      }
      align();
    }
  }
  return bytes;
}

std::vector<Instr> generate_group(const Graph& g, const Group& group, const TilingPlan& plan,
                                  const DramLayout& layout, const HwConfig& hw, bool mirror) {
  std::vector<Instr> code;

  auto spm_addr = [&](int buffer) {
    const SpmBuffer& b = plan.buffers[buffer];
    int64_t at = mirror ? (hw.spm_bytes - b.offset - b.bytes) / 16 * 16 : b.offset;
    return static_cast<int32_t>(at);
  };

  // DRAM address of the first byte of a region.
  auto dram_addr = [&](int value, const Hwc& full, const Region& r) {
    const Value& v = g.values[value];
    int64_t row = v.view_stride != 0 ? v.view_stride : int64_t{full.w} * full.c;
    return static_cast<int32_t>(layout.value.at(owner_of(g, value)) + v.view_offset + r.h0 * row + r.c0);
  };

  auto emit_load = [&](int buffer) {
    const SpmBuffer& b = plan.buffers[buffer];
    Instr in;
    if (b.kind == BufferKind::Weight || b.kind == BufferKind::Params) {
      in = weight_shape(g, b);
      int64_t base = 0, per_channel = b.bytes / (b.region.c1 - b.region.c0);
      if (b.kind == BufferKind::Weight) {
        const Value& v = g.values[b.value];
        base = layout.value.at(owner_of(g, b.value)) + v.view_offset;
        if (v.view_stride != 0) per_channel = v.view_stride;
      } else {
        base = layout.params.at(b.node);
      }
      in.dram = static_cast<int32_t>(base + b.region.c0 * per_channel);
    } else {
      bool flat = b.kind == BufferKind::Input && g.nodes[group.nodes[0]].op == OpKind::Gemm;
      Hwc full = flat ? Hwc{1, 1, b.region.c1} : hwc_of(g.values[b.value].shape);
      in = dma_shape(true, full, b.region, g.values[b.value].view_stride);
      in.dram = dram_addr(b.value, full, b.region);
    }
    in.dst = spm_addr(buffer);
    code.push_back(in);
  };

  int out_value = group_output(g, group);
  Hwc out_full = hwc_of(g.values[out_value].shape);

  for (size_t t = 0; t < plan.tiles.size(); t++) {
    const Tile& tile = plan.tiles[t];

    // 1. Load every buffer that starts its life at this tile.
    for (size_t b = 0; b < plan.buffers.size(); b++) {
      bool from_dram = plan.buffers[b].kind != BufferKind::Temp;
      if (from_dram && plan.buffers[b].first_tile == static_cast<int>(t)) emit_load(static_cast<int>(b));
    }

    // 2. Compute, one op of the chain after the other.
    int chain_value = g.nodes[group.nodes[0]].inputs[0];
    int chain_buffer = tile.input;
    for (size_t k = 0; k < group.nodes.size(); k++) {
      const Node& n = g.nodes[group.nodes[k]];
      if (!is_fused_relu(g, group, k)) {
        Instr in = compute_shape(g, group, k, tile.nodes[k]);
        in.src = spm_addr(chain_buffer);
        in.dst = spm_addr(tile.output[k]);
        if (in.op == Opcode::Conv) {
          in.src2 = spm_addr(tile.weight[k]);
          in.params = spm_addr(tile.params[k]);
        }
        bool table = in.op == Opcode::VecSoftmax || in.op == Opcode::VecLookup || in.op == Opcode::VecLayerNorm;
        if (table) in.params = spm_addr(tile.params[k]);
        if (in.op == Opcode::VecAdd) {
          // The chain may arrive as the first or as the second operand of the Add.
          bool first = n.inputs[0] == chain_value;
          in.src2 = spm_addr(tile.operand[k]);
          in.mult_a = n.attrs.mult[first ? 0 : 1];
          in.mult_b = n.attrs.mult[first ? 1 : 0];
          in.shift = n.attrs.shift[0];
        }
        if (in.op == Opcode::VecAvgPool) {
          in.mult_a = n.attrs.mult[0];
          in.shift = n.attrs.shift[0];
        }
        code.push_back(in);
      }
      chain_value = n.output;
      chain_buffer = tile.output[k];
    }

    // 3. Store the final result.
    const Region& region = tile.nodes.back().out;
    Instr store = dma_shape(false, out_full, region, g.values[out_value].view_stride);
    store.src = spm_addr(chain_buffer);
    store.dram = dram_addr(out_value, out_full, region);
    code.push_back(store);
  }
  return code;
}

}  // namespace tnpu
