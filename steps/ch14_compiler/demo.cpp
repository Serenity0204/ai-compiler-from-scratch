// Chapter 14 demo: switch the optimizations on one by one and measure each step.
#include <algorithm>
#include <cstdio>
#include <string>

#include "common/demo_util.h"
#include "ch03_interpreter/interpreter.h"
#include "ch12_runtime/runtime.h"

using namespace tnpu;

int main() {
  struct Step { const char* name; CompileOptions options; };
  const MemStrategy kNaive = MemStrategy::Naive, kGreedy = MemStrategy::GreedyBySize;
  std::vector<Step> steps = {
      {"baseline", options(false, false, kNaive, SchedMode::Serial)},
      {"+ operator fusion", options(true, false, kNaive, SchedMode::Serial)},
      {"+ memory planning", options(true, false, kGreedy, SchedMode::Serial)},
      {"+ parallel engines", options(true, false, kGreedy, SchedMode::InOrder)},
      {"+ double buffer, list sched", options(true, true, kGreedy, SchedMode::List)}};

  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx");
  std::vector<int> labels = load_idx_labels("models/data/test-labels.idx");

  for (std::string name : {"mlp", "cnn"}) {
    Graph g = load_int8_model(name);
    std::printf("%s\n  %-28s %8s %8s %12s %12s %9s\n", name.c_str(), "", "cycles", "speedup", "DRAM traffic",
                "activations", "MXU busy");
    int64_t base = 0;
    for (const Step& s : steps) {
      CompileResult r = compile_int8_graph(g, s.options);
      SimStats t = timing(r);
      if (base == 0) base = t.total_cycles;
      std::printf("  %-28s %8d %7.2fx %10d B %10d B %8.1f%%\n", s.name, static_cast<int>(t.total_cycles),
                  static_cast<double>(base) / t.total_cycles, static_cast<int>(t.dram_read_bytes + t.dram_write_bytes),
                  static_cast<int>(r.arena_bytes), 100.0 * t.busy_cycles[MXU] / t.total_cycles);
    }
    Session session(compile_int8_graph(g, CompileOptions()).program);
    int hits = 0, exact = 0;
    for (size_t i = 0; i < images.size(); i++) {
      Tensor p = session.run(images[i]);
      hits += std::max_element(p.f32.begin(), p.f32.end()) - p.f32.begin() == labels[i];
      if (i < 20) exact += max_abs_diff(p, run_graph(g, {images[i]})) == 0;
    }
    std::printf("  correct: %d / 200, bit-exact with the interpreter: %d / 20\n\n", hits, exact);
  }
  return 0;
}
