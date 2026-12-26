#include "ch14_compiler/compiler.h"

#include <algorithm>

#include "ch10_codegen/codegen.h"
#include "ch04_passes/passes.h"
#include "ch05_quantize/quantize.h"
#include "ch06_simulator/simulator.h"
#include "ch08_memory/views.h"

namespace tnpu {

// ---------------------------------------------------------------- host / accelerator split

static HostStep to_host_step(const Graph& g, const Node& n) {
  HostStep s;
  switch (n.op) {
    case OpKind::Transpose: s.op = HostOp::Transpose; s.perm = n.attrs.perm; return s;
    case OpKind::Flatten: s.op = HostOp::Reshape; s.shape = g.values[n.output].shape; return s;
    case OpKind::Softmax: s.op = HostOp::Softmax; return s;
    case OpKind::Quantize: s.op = HostOp::Quantize; s.scale = g.values[n.output].scale; return s;
    case OpKind::Dequantize: s.op = HostOp::Dequantize; s.scale = g.values[n.inputs[0]].scale; return s;
    default: break;
  }
  check(false, "the host cannot run '" + n.name + "' (" + op_name(n.op) + ")");
  return s;
}

// The graph must look like:  host steps -> Quantize -> int8 region -> Dequantize -> host steps.
static void split_host_steps(const Graph& g, Program& p, int& npu_input, int& npu_output) {
  check(g.inputs.size() == 1 && g.outputs.size() == 1, "exactly one input and one output are supported");
  int quantize = -1, dequantize = -1;
  size_t covered = 0;  // nodes accounted for
  for (size_t i = 0; i < g.nodes.size(); i++) {
    const Node& n = g.nodes[i];
    if (n.op == OpKind::Quantize) {
      check(quantize < 0, "several entries into the int8 region: is there an unsupported op in the middle?");
      quantize = static_cast<int>(i);
    }
    if (n.op == OpKind::Dequantize) {
      check(dequantize < 0, "several exits from the int8 region: is there an unsupported op in the middle?");
      dequantize = static_cast<int>(i);
    }
    if (npu_supports(n.op) && g.values[n.output].dtype == DType::I8) covered++;
  }
  check(quantize >= 0 && dequantize >= 0, "nothing to run on the accelerator");

  // Walk backwards from Quantize to the graph input.
  for (int i = quantize; i >= 0; i = g.producer_of(g.nodes[i].inputs[0])) {
    p.pre.insert(p.pre.begin(), to_host_step(g, g.nodes[i]));
    covered++;
  }
  // Walk forwards from Dequantize to the graph output.
  for (int i = dequantize; i >= 0;) {
    p.post.push_back(to_host_step(g, g.nodes[i]));
    covered++;
    std::vector<int> users = g.users_of(g.nodes[i].output);
    i = users.empty() ? -1 : users[0];
  }
  check(covered == g.nodes.size(), "unsupported mix of host and accelerator ops");
  npu_input = g.nodes[quantize].output;
  npu_output = g.nodes[dequantize].inputs[0];
  p.input_shape = g.values[g.inputs[0]].shape;
  p.output_shape = g.values[npu_output].shape;
}

// ---------------------------------------------------------------- back end

static std::vector<int> owners(const Graph& g, std::vector<int> values) {
  for (int& v : values) v = owner_of(g, v);
  return values;
}

CompileResult compile_int8_graph(const Graph& int8_graph, const CompileOptions& opt) {
  verify(int8_graph);
  CompileResult r;
  r.graph = int8_graph;
  assign_views(r.graph);
  const Graph& g = r.graph;
  Program& p = r.program;
  p.name = g.name;
  p.hw = opt.hw;
  int npu_input = -1, npu_output = -1;
  split_host_steps(g, p, npu_input, npu_output);
  check(owner_of(g, npu_output) == npu_output, "the result of the int8 region must not be a view");

  // 1. Fusion and tiling. If a fused chain cannot fit into the scratchpad, shorten it.
  std::vector<Group> groups = fuse_ops(g, opt.fuse);
  std::vector<TilingPlan> tilings;
  for (size_t i = 0; i < groups.size(); i++) {
    TilingPlan plan;
    while (!choose_tiling(g, groups[i], opt.hw, opt.double_buffer, plan)) {
      check(groups[i].nodes.size() > 1, "'" + group_name(g, groups[i]) +
                                            "' does not fit into the scratchpad, even with the smallest tile");
      split_group(groups, static_cast<int>(i));
    }
    tilings.push_back(plan);
  }

  // 2. Order the groups so that few activations are alive at the same time.
  std::vector<OrderTask> tasks;
  std::map<int, int64_t> size;
  size[npu_input] = num_elements(g.values[npu_input].shape);
  for (const Group& group : groups) {
    int out = owner_of(g, group_output(g, group));
    tasks.push_back({owners(g, group_inputs(g, group)), out});
    size[out] = num_elements(g.values[out].shape);
  }
  for (int i : order_for_memory(tasks, size, {npu_output})) {
    r.groups.push_back(groups[i]);
    r.tilings.push_back(tilings[i]);
  }

  // 3. Plan the activation arena in DRAM. Time unit: one group.
  int steps = static_cast<int>(r.groups.size());
  std::vector<int> block_value;  // value id of each block
  for (const auto& entry : size) {
    MemBlock b;
    b.name = g.values[entry.first].name;
    b.size = entry.second;
    bool written = false;
    for (int s = 0; s < steps; s++) {
      if (owner_of(g, group_output(g, r.groups[s])) == entry.first) {
        if (!written) b.first = s;  // the first of its producers
        written = true;
        b.last = s;
      }
      std::vector<int> in = owners(g, group_inputs(g, r.groups[s]));
      if (std::find(in.begin(), in.end(), entry.first) != in.end()) b.last = std::max(b.last, s);
    }
    if (entry.first == npu_output) b.last = steps;  // the host still has to read it
    r.blocks.push_back(b);
    block_value.push_back(entry.first);
  }
  r.arena_bytes = plan_memory(r.blocks, opt.memory);
  r.arena_lower_bound = memory_lower_bound(r.blocks);
  verify_memory_plan(r.blocks);

  // 4. DRAM layout: constants first, then the arena.
  DramLayout layout;
  p.constants = layout_constants(g, r.groups, layout);
  int64_t arena = static_cast<int64_t>(p.constants.size());
  for (size_t i = 0; i < r.blocks.size(); i++) layout.value[block_value[i]] = arena + r.blocks[i].offset;
  p.dram_bytes = arena + r.arena_bytes;
  check(p.dram_bytes < INT32_MAX, "model is too large for 32-bit addresses");
  p.input_addr = layout.value.at(npu_input);
  p.output_addr = layout.value.at(npu_output);

  // 5. Code generation, then instruction scheduling over the whole program.
  std::vector<Instr> code;
  for (int s = 0; s < steps; s++) {
    // Neighbouring groups use opposite ends of the scratchpad, so that the next group can
    // often start loading while the previous one is still finishing.
    bool mirror = opt.double_buffer && s % 2 == 1;
    std::vector<Instr> part = generate_group(g, r.groups[s], r.tilings[s], layout, opt.hw, mirror);
    for (Instr& in : part) {
      in.tag = s;
      code.push_back(in);
    }
  }
  p.instrs = schedule_instructions(opt.hw, code, opt.sched);
  for (const Instr& in : p.instrs) r.group_of_instr.push_back(in.tag);

  // 6. Never hand out a program with missing synchronization.
  check_races(p.instrs);
  return r;
}

CompileResult compile_model(Graph g, const std::vector<Tensor>& calibration,
                            const CompileOptions& options, std::vector<std::string>* log) {
  std::vector<std::string> pass_log = optimize_graph(g);
  if (log != nullptr) *log = pass_log;
  Graph q = quantize_graph(g, calibrate(g, calibration));
  return compile_int8_graph(q, options);
}

}  // namespace tnpu
