// Chapter 9 demo: cutting work into tiles that fit into the scratchpad.
#include <cstdio>

#include "common/demo_util.h"

using namespace tnpu;

int main() {
  Graph g = load_int8_model("cnn");
  HwConfig hw;
  std::vector<Group> groups = fuse_ops(g, true);

  std::printf("== 1. Which rows does each op of a tile need? ==\n");
  const Group& chain = groups[2];  // conv3 + add + relu3 + pool1
  TilingPlan plan = build_tiling(g, chain, hw, 4, 16, true, false);
  for (size_t t = 0; t < plan.tiles.size(); t++) {
    std::printf("tile %d:", static_cast<int>(t));
    for (int k = static_cast<int>(chain.nodes.size()) - 1; k >= 0; k--) {
      const NodeTile& n = plan.tiles[t].nodes[k];
      std::printf("  %s out [%d,%d)", g.nodes[chain.nodes[k]].name.c_str(), n.out.h0, n.out.h1);
    }
    std::printf("  <- input rows [%d,%d)\n", plan.tiles[t].nodes[0].in.h0, plan.tiles[t].nodes[0].in.h1);
  }

  std::printf("\n== 2. Tile height is a trade-off (conv2 + relu2, double buffering) ==\n");
  std::printf("  %6s %6s %12s %16s\n", "rows", "tiles", "scratchpad", "estimated cycles");
  for (int h : {28, 14, 7, 4, 2, 1}) {
    TilingPlan p = build_tiling(g, groups[1], hw, h, 16, true, true);
    std::printf("  %6d %6d %10d B %16d%s\n", h, static_cast<int>(p.tiles.size()), static_cast<int>(p.spm_bytes),
                static_cast<int>(p.estimated_cycles), p.spm_bytes > hw.spm_bytes ? "   does not fit" : "");
  }

  std::printf("\n== 3. What the search picks ==\n");
  for (const Group& group : groups) {
    TilingPlan best;
    choose_tiling(g, group, hw, true, best);
    std::printf("  %-24s %2d tiles of %d rows x %d channels, %5d B, estimated %d cycles\n", group_name(g, group).c_str(),
                static_cast<int>(best.tiles.size()), best.tile_h, best.tile_c, static_cast<int>(best.spm_bytes),
                static_cast<int>(best.estimated_cycles));
  }

  std::printf("\n== 4. Smaller scratchpads ==\n");
  for (int kb : {64, 32, 16, 8, 4}) {
    CompileOptions o;
    o.hw.spm_bytes = kb * 1024;
    try {
      std::printf("  %2d KB: %d cycles\n", kb, static_cast<int>(timing(compile_int8_graph(g, o)).total_cycles));
    } catch (const std::exception& e) {
      std::printf("  %2d KB: %s\n", kb, e.what());
    }
  }
  return 0;
}
