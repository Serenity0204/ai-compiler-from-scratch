// Chapter 7 demo: what fusion does to the CNN.
#include <cstdio>

#include "common/demo_util.h"

using namespace tnpu;

int main() {
  Graph g = load_int8_model("cnn");

  std::printf("== 1. Groups ==\n");
  for (const Group& group : fuse_ops(g, true)) {
    std::printf("  %-24s reads", group_name(g, group).c_str());
    for (int v : group_inputs(g, group)) std::printf(" %%%s", g.values[v].name.c_str());
    int out = group_output(g, group);
    std::printf(", writes %%%s (%d users)\n", g.values[out].name.c_str(), static_cast<int>(g.users_of(out).size()));
  }

  std::printf("\n== 2. Effect (no overlap between engines yet) ==\n");
  std::printf("  %-10s %7s %13s %13s %9s\n", "", "groups", "DRAM read", "DRAM written", "cycles");
  for (bool fuse : {false, true}) {
    CompileResult r = compile_int8_graph(g, options(fuse, false, MemStrategy::GreedyBySize, SchedMode::Serial));
    SimStats s = timing(r);
    std::printf("  %-10s %7d %11d B %11d B %9d\n", fuse ? "fused" : "separate", static_cast<int>(r.groups.size()),
                static_cast<int>(s.dram_read_bytes), static_cast<int>(s.dram_write_bytes), static_cast<int>(s.total_cycles));
  }
  return 0;
}
