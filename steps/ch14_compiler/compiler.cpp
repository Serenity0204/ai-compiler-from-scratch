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
    case OpKind::Quantize: s.op = HostOp::Quantize; s.scale = g.values[n.output].scale; s.channel_scales = g.values[n.output].channel_scales; return s;
    case OpKind::Dequantize: s.op = HostOp::Dequantize; s.scale = g.values[n.inputs[0]].scale; return s;
    default: break;
  }
  check(false, "the host cannot run '" + n.name + "' (" + op_name(n.op) + ")");
  return s;
}

// The graph must look like:  host steps -> Quantize -> int8 region -> Dequantize -> host steps.
// Caches (chapter 20) are additional int8 inputs and outputs. The host never sees them. A program
// that only fills caches has no Dequantize, and npu_output stays -1.
static void split_host_steps(const Graph& g, Program& p, int& npu_input, int& npu_output) {
  size_t inputs = 0, outputs = 0;
  for (int id : g.inputs) inputs += g.is_cache(id) ? 0 : 1;
  for (int id : g.outputs) {
    int producer = g.producer_of(id);
    outputs += producer >= 0 && g.nodes[producer].op == OpKind::Append ? 0 : 1;
  }
  bool only_caches = outputs == 0 && !g.outputs.empty();
  check(inputs == 1 && (outputs == 1 || only_caches), "exactly one input and one output are supported");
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
  check(quantize >= 0 && (dequantize >= 0 || only_caches), "nothing to run on the accelerator");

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
  p.input_shape = g.values[g.inputs[0]].shape;
  if (dequantize < 0) return;
  npu_output = g.nodes[dequantize].inputs[0];
  p.output_shape = g.values[npu_output].shape;
}

// ---------------------------------------------------------------- back end

static std::vector<int> owners(const Graph& g, std::vector<int> values) {
  for (int& v : values) v = owner_of(g, v);
  return values;
}

// A graph on its way through the back end.
struct Unit {
  CompileResult r;
  DramLayout layout;
  std::vector<int> block_value;  // value id of each block of the arena
  int npu_input = -1, npu_output = -1;
};

// Everything that can be decided without looking at the other graphs.
static Unit plan_unit(const Graph& int8_graph, const CompileOptions& opt) {
  verify(int8_graph);
  Unit u;
  CompileResult& r = u.r;
  r.graph = int8_graph;
  assign_views(r.graph);
  const Graph& g = r.graph;
  Program& p = r.program;
  p.name = g.name;
  p.hw = opt.hw;
  p.max_position = max_position(g);
  split_host_steps(g, p, u.npu_input, u.npu_output);
  int npu_input = u.npu_input, npu_output = u.npu_output;
  check(npu_output < 0 || owner_of(g, npu_output) == npu_output, "the result of the int8 region must not be a view");

  // 1. Fusion and tiling. If a fused chain cannot fit into the scratchpad, shorten it.
  std::vector<Group> groups = fuse_ops(g, opt.fuse);
  std::vector<TilingPlan> tilings;
  std::map<std::string, TilingPlan> known;  // groups of earlier layers with the same shapes
  for (size_t i = 0; i < groups.size(); i++) {
    TilingPlan plan;
    auto same = known.find(tiling_key(g, groups[i]));
    if (same != known.end()) {
      const TilingPlan& t = same->second;
      tilings.push_back(build_tiling(g, groups[i], opt.hw, t.tile_h, t.tile_c, t.channels_outer, opt.double_buffer));
      continue;
    }
    while (!choose_tiling(g, groups[i], opt.hw, opt.double_buffer, plan)) {
      check(groups[i].nodes.size() > 1, "'" + group_name(g, groups[i]) +
                                            "' does not fit into the scratchpad, even with the smallest tile");
      split_group(groups, static_cast<int>(i));
    }
    known[tiling_key(g, groups[i])] = plan;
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
  for (int id : g.inputs) {
    if (g.is_cache(id)) size[id] = 0;  // always there, whatever the order is
  }
  for (int i : order_for_memory(tasks, size, npu_output >= 0 ? std::vector<int>{npu_output} : std::vector<int>{})) {
    r.groups.push_back(groups[i]);
    r.tilings.push_back(tilings[i]);
  }

  // 3. Plan the activation arena in DRAM. Time unit: one group.
  int steps = static_cast<int>(r.groups.size());
  for (const auto& entry : size) {
    if (g.is_cache(entry.first)) continue;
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
    u.block_value.push_back(entry.first);
  }
  r.arena_bytes = plan_memory(r.blocks, opt.memory);
  r.arena_lower_bound = memory_lower_bound(r.blocks);
  verify_memory_plan(r.blocks);

  return u;
}

// Needs all addresses.
static void generate_code(Unit& u, const CompileOptions& opt) {
  CompileResult& r = u.r;
  const Graph& g = r.graph;
  Program& p = r.program;
  int steps = static_cast<int>(r.groups.size());

  // 5. Code generation, then instruction scheduling over the whole program.
  std::vector<Instr> code;
  for (int s = 0; s < steps; s++) {
    // Neighbouring groups use opposite ends of the scratchpad, so that the next group can
    // often start loading while the previous one is still finishing.
    bool mirror = opt.double_buffer && s % 2 == 1;
    std::vector<Instr> part = generate_group(g, r.groups[s], r.tilings[s], u.layout, opt.hw, mirror);
    for (Instr& in : part) {
      in.tag = s;
      code.push_back(in);
    }
  }
  p.instrs = schedule_instructions(opt.hw, code, opt.sched);
  for (const Instr& in : p.instrs) r.group_of_instr.push_back(in.tag);

  // 6. Never hand out a program with missing synchronization.
  check_races(p.instrs);
}

std::vector<CompileResult> compile_int8_graphs(const std::vector<Graph>& graphs, const CompileOptions& opt) {
  std::vector<Unit> units;
  for (const Graph& g : graphs) units.push_back(plan_unit(g, opt));

  // 4. DRAM layout: constants first, then the caches, then the arena.
  ConstantPool constants;
  for (Unit& u : units) layout_constants(u.r.graph, u.r.groups, u.layout, constants);
  int64_t caches = static_cast<int64_t>(constants.bytes().size()), end = caches;
  std::map<std::string, int64_t> cache_address;
  std::map<std::string, const Value*> first_user;
  for (Unit& u : units) {
    const Graph& g = u.r.graph;
    for (int id : g.inputs) {
      if (!g.is_cache(id)) continue;
      const Value& v = g.values[id];
      if (first_user.count(v.name) == 0) {
        first_user[v.name] = &v;
        cache_address[v.name] = end;
        end += (num_elements(v.shape) + 15) / 16 * 16;
      }
      const Value& other = *first_user[v.name];
      check(v.shape == other.shape && v.scale == other.scale, "the programs disagree about the cache '" + v.name + "'");
      u.layout.value[id] = cache_address[v.name];
    }
  }
  int64_t arena = end, arena_bytes = 0;  // the programs never run at the same time: one arena is enough
  for (const Unit& u : units) arena_bytes = std::max(arena_bytes, u.r.arena_bytes);

  std::vector<CompileResult> results;
  for (Unit& u : units) {
    CompileResult& r = u.r;
    Program& p = r.program;
    for (size_t i = 0; i < r.blocks.size(); i++) u.layout.value[u.block_value[i]] = arena + r.blocks[i].offset;
    if (results.empty()) p.constants = constants.bytes();
    r.cache_bytes = arena - caches;
    p.dram_bytes = arena + arena_bytes;
    check(p.dram_bytes < INT32_MAX, "model is too large for 32-bit addresses");
    p.input_addr = u.layout.value.at(u.npu_input);
    if (u.npu_output >= 0) p.output_addr = u.layout.value.at(u.npu_output);
    generate_code(u, opt);
    results.push_back(std::move(r));
  }
  return results;
}

CompileResult compile_int8_graph(const Graph& int8_graph, const CompileOptions& opt) {
  return std::move(compile_int8_graphs({int8_graph}, opt)[0]);
}

CompileResult compile_model(Graph g, const std::vector<Tensor>& calibration,
                            const CompileOptions& options, std::vector<std::string>* log) {
  std::vector<std::string> pass_log = optimize_graph(g);
  if (log != nullptr) *log = pass_log;
  Graph q = quantize_graph(g, calibrate(g, calibration));
  return compile_int8_graph(q, options);
}

}  // namespace tnpu
