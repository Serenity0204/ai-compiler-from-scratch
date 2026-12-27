// compiler.h - The driver that connects all stages.
#pragma once

#include <string>
#include <vector>

#include "backend/fusion.h"
#include "ir/graph.h"
#include "backend/memory_planner.h"
#include "runtime/program.h"
#include "backend/scheduler.h"
#include "backend/tiling.h"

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
  int64_t cache_bytes = 0;           // memory that survives from one run to the next
};

// Back end: int8 graph -> program.
CompileResult compile_int8_graph(const Graph& int8_graph, const CompileOptions& options);

// Several graphs that work together. Their programs share one DRAM: constants are
// stored once, and caches with the same name are the same memory.
std::vector<CompileResult> compile_int8_graphs(const std::vector<Graph>& graphs, const CompileOptions& options);

// Everything: optimize, quantize, compile. `log` receives the optimization log if not null.
CompileResult compile_model(Graph f32_graph, const std::vector<Tensor>& calibration,
                            const CompileOptions& options, std::vector<std::string>* log = nullptr);

}  // namespace tnpu
