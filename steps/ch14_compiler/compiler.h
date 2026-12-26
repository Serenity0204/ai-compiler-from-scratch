// compiler.h - The driver that connects all stages.
#pragma once

#include <string>
#include <vector>

#include "ch07_fusion/fusion.h"
#include "ch01_graph/graph.h"
#include "ch08_memory/memory_planner.h"
#include "ch12_runtime/program.h"
#include "ch11_schedule/scheduler.h"
#include "ch09_tiling/tiling.h"

namespace tnpu {

struct CompileOptions {
  HwConfig hw;
  bool fuse = true;
  bool double_buffer = true;
  MemStrategy memory = MemStrategy::GreedyBySize;
  SchedMode sched = SchedMode::List;
};

// The program plus everything worth looking at.
struct CompileResult {
  Program program;
  Graph graph;                       // the int8 graph that was compiled
  std::vector<Group> groups;         // in execution order
  std::vector<TilingPlan> tilings;   // one per group
  std::vector<int> group_of_instr;   // which group each instruction belongs to, for profiling
  std::vector<MemBlock> blocks;      // activations in DRAM, offsets relative to the arena
  int64_t arena_bytes = 0;           // size of the activation arena
  int64_t arena_lower_bound = 0;
  int64_t cache_bytes = 0;           // memory that survives from one run to the next (chapter 20)
};

// Back end: int8 graph -> program.
CompileResult compile_int8_graph(const Graph& int8_graph, const CompileOptions& options);

// Several graphs that work together, see chapter 20. Their programs share one DRAM: constants are
// stored once, and caches with the same name are the same memory.
std::vector<CompileResult> compile_int8_graphs(const std::vector<Graph>& graphs, const CompileOptions& options);

// Everything: optimize, quantize, compile. `log` receives the optimization log if not null.
CompileResult compile_model(Graph f32_graph, const std::vector<Tensor>& calibration,
                            const CompileOptions& options, std::vector<std::string>* log = nullptr);

}  // namespace tnpu
