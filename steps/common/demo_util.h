// demo_util.h - Shared by the demos of chapters 7 to 14.
#pragma once

#include <string>
#include <vector>

#include "ch14_compiler/compiler.h"
#include "ch02_import/importer.h"
#include "ch04_passes/passes.h"
#include "ch05_quantize/quantize.h"
#include "ch06_simulator/simulator.h"

namespace tnpu {

// Front end only: import, optimize, quantize.
inline Graph load_int8_model(const std::string& name) {
  Graph g = load_tgraph("models/" + name + ".tgraph");
  optimize_graph(g);
  return quantize_graph(g, calibrate(g, load_idx_images("models/data/calib-images.idx")));
}

inline CompileOptions options(bool fuse, bool double_buffer, MemStrategy mem, SchedMode sched) {
  CompileOptions o;
  o.fuse = fuse;
  o.double_buffer = double_buffer;
  o.memory = mem;
  o.sched = sched;
  return o;
}

inline SimStats timing(const CompileResult& r) { return simulate_timing(r.program.hw, r.program.instrs); }

}  // namespace tnpu
