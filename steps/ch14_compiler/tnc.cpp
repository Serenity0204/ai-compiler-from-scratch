// tnc - the TinyNPU compiler:  model.tgraph -> model.tnpu
#include <cstdio>
#include <exception>
#include <string>

#include "ch14_compiler/compiler.h"
#include "ch02_import/importer.h"
#include "ch13_mlir/mlir_export.h"
#include "ch04_passes/passes.h"
#include "ch06_simulator/simulator.h"
#include "common/svg.h"

using namespace tnpu;

static const char* kUsage =
    "usage: tnc MODEL.tgraph [options]\n"
    "  -o FILE            write the compiled program (default: a.tnpu)\n"
    "  --calib FILE       idx image file used to calibrate quantization\n"
    "                     (default: models/data/calib-images.idx)\n"
    "  --spm KB           scratchpad size (default: 32)\n"
    "  --no-fuse          every op becomes its own group\n"
    "  --no-double-buffer reuse scratchpad buffers immediately\n"
    "  --mem STRATEGY     naive | first-fit | greedy (default)\n"
    "  --sched MODE       serial | in-order | list (default)\n"
    "  --dump-graph       print the optimized int8 graph\n"
    "  --dump-asm         print the final instructions\n"
    "  --emit-mlir FILE   also write the optimized f32 graph as MLIR\n"
    "  --emit-svg PREFIX  also write PREFIX-timeline.svg and PREFIX-memory.svg\n";

int main(int argc, char** argv) {
  std::string model, output = "a.tnpu", calib = "models/data/calib-images.idx", mlir, svg;
  bool dump_graph = false, dump_asm = false;
  CompileOptions opt;
  try {
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto value = [&] {
        check(i + 1 < argc, a + " needs a value");
        return std::string(argv[++i]);
      };
      if (a == "-h" || a == "--help") { std::printf("%s", kUsage); return 0; }
      else if (a == "-o") output = value();
      else if (a == "--calib") calib = value();
      else if (a == "--spm") {
        int kb = std::stoi(value());
        check(kb >= 1 && kb <= 1024, "--spm must be between 1 and 1024");
        opt.hw.spm_bytes = kb * 1024;
      }
      else if (a == "--no-fuse") opt.fuse = false;
      else if (a == "--no-double-buffer") opt.double_buffer = false;
      else if (a == "--dump-graph") dump_graph = true;
      else if (a == "--dump-asm") dump_asm = true;
      else if (a == "--emit-mlir") mlir = value();
      else if (a == "--emit-svg") svg = value();
      else if (a == "--mem") {
        std::string v = value();
        if (v == "naive") opt.memory = MemStrategy::Naive;
        else if (v == "first-fit") opt.memory = MemStrategy::FirstFit;
        else if (v == "greedy") opt.memory = MemStrategy::GreedyBySize;
        else check(false, "unknown memory strategy " + v);
      }
      else if (a == "--sched") {
        std::string v = value();
        if (v == "serial") opt.sched = SchedMode::Serial;
        else if (v == "in-order") opt.sched = SchedMode::InOrder;
        else if (v == "list") opt.sched = SchedMode::List;
        else check(false, "unknown scheduling mode " + v);
      }
      else if (a[0] == '-') check(false, "unknown option " + a);
      else model = a;
    }
    if (model.empty()) { std::fprintf(stderr, "%s", kUsage); return 2; }

    Graph g = load_tgraph(model);
    std::printf("imported  %s: %d nodes\n", g.name.c_str(), static_cast<int>(g.nodes.size()));
    if (!mlir.empty()) {
      Graph optimized = g;
      optimize_graph(optimized);
      write_text_file(mlir, export_mlir(optimized));
      std::printf("wrote     %s\n", mlir.c_str());
    }

    std::vector<std::string> log;
    CompileResult r = compile_model(g, load_idx_images(calib), opt, &log);
    std::printf("optimized %d nodes left\n", static_cast<int>(r.graph.nodes.size()));
    for (const std::string& line : log) std::printf("          %s\n", line.c_str());
    if (dump_graph) std::printf("%s", to_string(r.graph).c_str());

    std::printf("groups\n");
    for (size_t i = 0; i < r.groups.size(); i++) {
      const TilingPlan& t = r.tilings[i];
      std::printf("  %-26s %3d tiles of %2d rows x %3d channels, %6lld B of scratchpad\n",
                  group_name(r.graph, r.groups[i]).c_str(), static_cast<int>(t.tiles.size()), t.tile_h,
                  t.tile_c, static_cast<long long>(t.spm_bytes));
    }
    std::printf("memory    activations %lld B (lower bound %lld B), constants %d B\n",
                static_cast<long long>(r.arena_bytes), static_cast<long long>(r.arena_lower_bound),
                static_cast<int>(r.program.constants.size()));
    SimStats stats = simulate_timing(opt.hw, r.program.instrs);
    std::printf("schedule  %d instructions, %lld cycles\n", static_cast<int>(r.program.instrs.size()),
                static_cast<long long>(stats.total_cycles));
    if (dump_asm) std::printf("%s", to_string(r.program).c_str());
    if (!svg.empty()) {
      write_text_file(svg + "-timeline.svg", timeline_svg(g.name, r.program.instrs, stats));
      write_text_file(svg + "-memory.svg", memory_svg(g.name, "group", {{strategy_name(opt.memory), r.blocks, r.arena_bytes}}));
    }
    save_program(r.program, output);
    std::printf("wrote     %s\n", output.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tnc: error: %s\n", e.what());
    return 1;
  }
  return 0;
}
