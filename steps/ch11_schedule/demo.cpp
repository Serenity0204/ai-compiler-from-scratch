// Chapter 11 demo: ordering groups and instructions. Pass a directory to also write an SVG.
#include <cstdio>
#include <string>

#include "ch10_codegen/dependencies.h"
#include "common/demo_util.h"
#include "common/svg.h"

using namespace tnpu;

int main(int argc, char** argv) {
  std::printf("== 1. Graph level: two branches ==\n");
  // x(10) -> A(100) -> B(10) --+
  //      \-> C(100) -> D(10) --+-> E(10)
  const char* names = "ABCDE";
  std::vector<OrderTask> tasks = {{{0}, 1}, {{1}, 2}, {{0}, 3}, {{3}, 4}, {{2, 4}, 5}};
  std::map<int, int64_t> size = {{0, 10}, {1, 100}, {2, 10}, {3, 100}, {4, 10}, {5, 10}};
  std::vector<int> breadth_first = {0, 2, 1, 3, 4};
  std::vector<int> best = order_for_memory(tasks, size, {5});
  for (const std::vector<int>& order : {breadth_first, best}) {
    std::printf("  ");
    for (int t : order) std::printf("%c ", names[t]);
    std::printf(" peak %d\n", static_cast<int>(peak_memory(tasks, size, {5}, order)));
  }

  std::printf("\n== 2. Instruction level: the CNN ==\n");
  Graph g = load_int8_model("cnn");
  std::vector<CompileResult> results;
  std::vector<SimStats> stats;
  std::vector<std::string> titles;
  struct Config { bool double_buffer; SchedMode mode; const char* title; };
  for (Config c : {Config{false, SchedMode::Serial, "1. 一次一条指令"}, Config{false, SchedMode::InOrder, "2. 引擎并行，保持原顺序"},
                   Config{true, SchedMode::InOrder, "3. 加上双缓冲，仍保持原顺序"}, Config{true, SchedMode::List, "4. 双缓冲 + 列表调度"}}) {
    results.push_back(compile_int8_graph(g, options(true, c.double_buffer, MemStrategy::GreedyBySize, c.mode)));
    stats.push_back(timing(results.back()));
    titles.push_back(c.title);
    const SimStats& s = stats.back();
    std::printf("  double buffer %-3s  %-8s  %4d instructions  %6d cycles  MXU busy %.1f%%\n", c.double_buffer ? "yes" : "no",
                sched_mode_name(c.mode), static_cast<int>(results.back().program.instrs.size()),
                static_cast<int>(s.total_cycles), 100.0 * s.busy_cycles[MXU] / s.total_cycles);
  }

  std::printf("\n== 3. How many waits are really needed? ==\n");
  std::vector<Instr> p = results.back().program.instrs;
  for (Instr& in : p) in.wait[0] = in.wait[1] = in.wait[2] = 0;
  std::vector<std::vector<int>> deps = build_dependencies(p);
  int between_engines = 0;
  for (size_t j = 0; j < p.size(); j++) {
    for (int i : deps[j]) between_engines += engine_of(p[i].op) != engine_of(p[j].op);
  }
  std::printf("  dependencies between engines: %d, waits emitted: %d\n", between_engines, insert_waits(p));

  if (argc > 1) {
    std::vector<TimelineRow> rows;
    for (size_t i = 0; i < results.size(); i++) rows.push_back({titles[i], &results[i].program.instrs, &stats[i]});
    write_text_file(std::string(argv[1]) + "/ch11_cnn_timelines.svg", timelines_svg("同一个 CNN，四种排法（编译器实际输出）", rows));
  }
  return 0;
}
