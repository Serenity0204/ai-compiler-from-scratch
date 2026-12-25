// Fusion, memory planning, tiling, scheduling (chapters 7, 8, 9, 11).
#include <algorithm>
#include <numeric>
#include <random>

#include "mini_test.h"
#include "ch07_fusion/fusion.h"
#include "ch08_memory/memory_planner.h"
#include "ch11_schedule/scheduler.h"
#include "ch06_simulator/simulator.h"
#include "ch09_tiling/tiling.h"

using namespace tnpu;

// ---------------------------------------------------------------- fusion

static int i8_node(Graph& g, OpKind op, const std::string& name, const std::vector<int>& in,
                   const Attrs& a = Attrs()) {
  return g.add_node(op, name, in, a);
}

static Graph residual() {
  Graph g;
  int x = g.add_input("x", {1, 8, 8, 4});
  g.values[x].dtype = DType::I8;
  int a = i8_node(g, OpKind::Relu, "a", {x});
  int b = i8_node(g, OpKind::Relu, "b", {a});
  int s = i8_node(g, OpKind::Add, "s", {a, b});
  g.outputs.push_back(i8_node(g, OpKind::Relu, "y", {s}));
  return g;
}

static void test_fusion_rules() {
  Graph g = residual();
  std::vector<Group> groups = fuse_ops(g, true);
  expect(groups.size() == 2, "a has two users and must end its group");
  expect(group_name(g, groups[0]) == "a" && group_name(g, groups[1]) == "b+s+y", "groups");
  expect(group_inputs(g, groups[1]) == std::vector<int>{g.nodes[0].output}, "reads only a");
  expect(fuse_ops(g, false).size() == 4, "fusion disabled");
  split_group(groups, 1);
  expect(groups.size() == 3 && group_name(g, groups[1]) == "b+s" && group_name(g, groups[2]) == "y", "split");
}

// ---------------------------------------------------------------- memory planning

static void test_memory_reuse() {
  // Two big blocks that are never alive together share the same bytes.
  std::vector<MemBlock> b = {{"a", 100, 0, 1, -1}, {"b", 50, 1, 2, -1}, {"c", 100, 2, 3, -1}};
  expect(plan_memory(b, MemStrategy::Naive, 1) == 250, "naive");
  expect(plan_memory(b, MemStrategy::GreedyBySize, 1) == 150, "greedy");
  expect(b[0].offset == 0 && b[2].offset == 0, "a and c share an address");
}

static void test_memory_random() {
  std::mt19937 rng(1);
  for (int round = 0; round < 300; round++) {
    std::vector<MemBlock> blocks;
    int n = 1 + static_cast<int>(rng() % 25);
    for (int i = 0; i < n; i++) {
      int first = static_cast<int>(rng() % 20);
      blocks.push_back({"b" + std::to_string(i), 1 + static_cast<int64_t>(rng() % 5000), first,
                        first + static_cast<int>(rng() % 6), -1});
    }
    int64_t naive = plan_memory(blocks, MemStrategy::Naive);
    for (MemStrategy s : {MemStrategy::Naive, MemStrategy::FirstFit, MemStrategy::GreedyBySize}) {
      int64_t total = plan_memory(blocks, s);
      verify_memory_plan(blocks);
      expect(total >= memory_lower_bound(blocks) && total <= naive, "between lower bound and naive");
      for (const MemBlock& b : blocks) expect(b.offset % 16 == 0, "aligned");
    }
  }
}

// ---------------------------------------------------------------- tiling

static void test_input_rows() {
  int i0, i1, pad;
  input_rows(0, 4, 3, 1, 1, 28, i0, i1, pad);
  expect(i0 == 0 && i1 == 5 && pad == 1, "top tile: one row of padding");
  input_rows(4, 8, 3, 1, 1, 28, i0, i1, pad);
  expect(i0 == 3 && i1 == 9 && pad == 0, "middle tile: one extra row on each side");
  input_rows(24, 28, 3, 1, 1, 28, i0, i1, pad);
  expect(i0 == 23 && i1 == 28 && pad == 0, "bottom tile");
  input_rows(2, 3, 2, 2, 0, 14, i0, i1, pad);
  expect(i0 == 4 && i1 == 6, "pooling");
}

// ---------------------------------------------------------------- graph scheduling

static void test_order_is_optimal() {
  // Compare the DP result with every possible order of small random graphs.
  std::mt19937 rng(5);
  for (int round = 0; round < 60; round++) {
    int n = 2 + static_cast<int>(rng() % 5);
    std::vector<OrderTask> tasks;
    std::map<int, int64_t> size;
    size[0] = 1 + static_cast<int64_t>(rng() % 100);
    for (int t = 0; t < n; t++) {
      OrderTask task;
      task.inputs.push_back(static_cast<int>(rng() % (t + 1)));
      if (rng() % 2) task.inputs.push_back(static_cast<int>(rng() % (t + 1)));
      task.output = t + 1;
      size[t + 1] = 1 + static_cast<int64_t>(rng() % 100);
      tasks.push_back(task);
    }
    std::vector<int> keep = {n};
    int64_t found = peak_memory(tasks, size, keep, order_for_memory(tasks, size, keep));
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    int64_t best = -1;
    do {
      bool legal = true;
      for (int i = 0; i < n && legal; i++) {
        for (int in : tasks[perm[i]].inputs) {
          if (in == 0) continue;
          legal = legal && std::find(perm.begin(), perm.begin() + i, in - 1) != perm.begin() + i;
        }
      }
      if (!legal) continue;
      int64_t peak = peak_memory(tasks, size, keep, perm);
      if (best < 0 || peak < best) best = peak;
    } while (std::next_permutation(perm.begin(), perm.end()));
    expect(found == best, "optimal in round " + std::to_string(round));
  }
}

static void test_greedy_order_is_legal() {
  // More than 16 tasks: the greedy fallback. peak_memory() rejects illegal orders.
  std::vector<OrderTask> tasks;
  std::map<int, int64_t> size;
  size[0] = 10;
  for (int t = 0; t < 30; t++) {
    tasks.push_back({{t / 2}, t + 1});
    size[t + 1] = 10;
  }
  std::vector<int> order = order_for_memory(tasks, size, {30});
  expect(order.size() == 30, "all tasks scheduled");
  peak_memory(tasks, size, {30}, order);
}

// ---------------------------------------------------------------- instruction scheduling

static void test_schedules_are_race_free() {
  // Random instructions on a tiny memory: conflicts everywhere.
  std::mt19937 rng(9);
  HwConfig hw;
  for (int round = 0; round < 100; round++) {
    std::vector<Instr> p;
    for (int i = 0; i < 40; i++) {
      Instr in;
      int kind = static_cast<int>(rng() % 3);
      int n = 1 + static_cast<int>(rng() % 64);
      in.src = static_cast<int>(rng() % 256);
      in.dst = static_cast<int>(rng() % 256);
      in.src2 = static_cast<int>(rng() % 256);
      in.dram = static_cast<int>(rng() % 256);
      if (kind < 2) {
        in.op = kind == 0 ? Opcode::DmaLoad : Opcode::DmaStore;
        in.rows = 1;
        in.row_bytes = in.dram_stride = n;
      } else {
        in.op = rng() % 2 ? Opcode::VecAdd : Opcode::VecRelu;
        in.in_h = in.in_w = in.out_h = in.out_w = 1;
        in.in_c = in.out_c = n;
        in.shift = 1;
        in.mult_a = in.mult_b = 1;
      }
      p.push_back(in);
    }
    // Reference: strictly one after the other.
    std::vector<int8_t> init(512);
    for (int8_t& v : init) v = static_cast<int8_t>(rng());
    auto run = [&](SchedMode mode, int64_t& cycles) {
      std::vector<Instr> s = schedule_instructions(hw, p, mode);
      check_races(s);
      Simulator sim(hw, 512);
      sim.write_dram(0, init.data(), 512);
      cycles = sim.run(s).total_cycles;
      std::vector<int8_t> out(512);
      sim.read_dram(0, out.data(), 512);
      return out;
    };
    int64_t serial = 0, in_order = 0, list = 0;
    std::vector<int8_t> want = run(SchedMode::Serial, serial);
    expect(run(SchedMode::InOrder, in_order) == want, "in-order keeps the result");
    expect(run(SchedMode::List, list) == want, "list scheduling keeps the result");
    expect(list <= in_order && in_order <= serial, "never slower");
  }
}

int main() {
  return run_tests({{"fusion rules", test_fusion_rules},
                    {"memory reuse", test_memory_reuse},
                    {"300 random memory plans", test_memory_random},
                    {"input rows of a tile", test_input_rows},
                    {"group order is optimal", test_order_is_optimal},
                    {"greedy order is legal", test_greedy_order_is_legal},
                    {"100 random instruction schedules", test_schedules_are_race_free}});
}
