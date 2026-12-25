// Chapter 8 demo: static memory planning. Pass a directory to also write SVG pictures.
#include <cstdio>
#include <string>

#include "common/demo_util.h"
#include "common/svg.h"

using namespace tnpu;

static std::vector<MemoryPanel> compare(const std::vector<MemBlock>& blocks) {
  std::vector<MemoryPanel> panels;
  for (MemStrategy s : {MemStrategy::Naive, MemStrategy::FirstFit, MemStrategy::GreedyBySize}) {
    std::vector<MemBlock> b = blocks;
    int64_t total = plan_memory(b, s);
    verify_memory_plan(b);
    std::printf("  %-15s %7d B  offsets:", strategy_name(s), static_cast<int>(total));
    if (b.size() <= 6) for (const MemBlock& x : b) std::printf(" %s@%d", x.name.c_str(), static_cast<int>(x.offset));
    else std::printf(" (%d blocks)", static_cast<int>(b.size()));
    std::printf("\n");
    panels.push_back({strategy_name(s), b, total});
  }
  std::printf("  %-15s %7d B\n", "lower bound", static_cast<int>(memory_lower_bound(blocks)));
  return panels;
}

int main(int argc, char** argv) {
  std::printf("== 1. Five blocks ==\n");
  std::vector<MemBlock> toy = {
      {"A", 80, 0, 0, -1}, {"B", 16, 0, 2, -1}, {"C", 80, 0, 1, -1}, {"D", 96, 1, 3, -1}, {"E", 96, 2, 2, -1}};
  for (const MemBlock& b : toy) {
    std::printf("  %s %3d B |", b.name.c_str(), static_cast<int>(b.size));
    for (int t = 0; t < 4; t++) std::printf("%s", t >= b.first && t <= b.last ? "###" : " . ");
    std::printf("|\n");
  }
  std::vector<MemoryPanel> toy_panels = compare(toy);

  std::printf("\n== 2. Activations of the CNN ==\n");
  Graph g = load_int8_model("cnn");
  std::vector<MemoryPanel> cnn_panels;
  for (bool fuse : {false, true}) {
    std::printf("%s\n", fuse ? "with fusion:" : "without fusion:");
    CompileResult r = compile_int8_graph(g, options(fuse, false, MemStrategy::GreedyBySize, SchedMode::Serial));
    std::vector<MemoryPanel> p = compare(r.blocks);
    if (!fuse) cnn_panels = p;
  }

  if (argc > 1) {
    std::string dir = argv[1];
    write_text_file(dir + "/ch08_toy_plans.svg", memory_svg("同样 5 块数据，三种摆法（红线 = 总共需要的内存）", "时间", toy_panels));
    write_text_file(dir + "/ch08_cnn_plans.svg", memory_svg("CNN 的中间结果（未融合）：编译器实际输出", "第几个 group", cnn_panels));
  }
  return 0;
}
