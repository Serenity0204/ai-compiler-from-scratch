// Chapter 12 demo: save a compiled program, load it like a deployed app would, profile it.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>

#include "common/demo_util.h"
#include "ch12_runtime/runtime.h"

using namespace tnpu;

int main() {
  // ---- on the developer's machine ----
  CompileResult r = compile_model(load_tgraph("models/cnn.tgraph"), load_idx_images("models/data/calib-images.idx"),
                                  CompileOptions());
  std::string file = (std::filesystem::temp_directory_path() / "ch12_cnn.tnpu").string();
  save_program(r.program, file);

  // ---- on the device ----
  Session session(load_program(file));
  Tensor image = load_idx_images("models/data/test-images.idx", 1)[0];
  Tensor p = session.run(image);
  int guess = static_cast<int>(std::max_element(p.f32.begin(), p.f32.end()) - p.f32.begin());

  std::printf("== 1. What the runtime does ==\n");
  const Program& prog = session.program();
  std::printf("load:  %d B of constants to DRAM address 0, %d B of DRAM in total\n",
              static_cast<int>(prog.constants.size()), static_cast<int>(prog.dram_bytes));
  std::printf("run:   host");
  for (const HostStep& s : prog.pre) std::printf(" %s", host_op_name(s.op));
  std::printf(" -> write input at %d -> %d instructions -> read output at %d -> host", static_cast<int>(prog.input_addr),
              static_cast<int>(prog.instrs.size()), static_cast<int>(prog.output_addr));
  for (const HostStep& s : prog.post) std::printf(" %s", host_op_name(s.op));
  std::printf("\nanswer: %d (%.1f%%)\n", guess, 100 * p.f32[guess]);

  std::printf("\n== 2. Profile ==\n%s", format_stats(session.stats()).c_str());

  std::printf("\n== 3. Profile per group ==\n");
  std::printf("  %-24s %7s %7s %7s %7s %7s\n", "group", "start", "end", "DMA", "MXU", "VPU");
  for (size_t i = 0; i < r.groups.size(); i++) {
    int64_t start = -1, end = 0, busy[kNumEngines] = {0, 0, 0};
    for (const TraceEvent& t : session.stats().trace) {
      if (prog.instrs[t.instr].tag != static_cast<int>(i)) continue;
      if (start < 0 || t.start < start) start = t.start;
      end = std::max(end, t.end);
      busy[t.engine] += t.end - t.start;
    }
    std::printf("  %-24s %7d %7d %7d %7d %7d\n", group_name(r.graph, r.groups[i]).c_str(), static_cast<int>(start),
                static_cast<int>(end), static_cast<int>(busy[DMA]), static_cast<int>(busy[MXU]), static_cast<int>(busy[VPU]));
  }
  return 0;
}
