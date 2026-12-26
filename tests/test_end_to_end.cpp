// The most important test: the accelerator must reproduce the int8 interpreter bit by bit,
// for every combination of compiler options.
#include <cstdio>
#include <fstream>

#include "mini_test.h"
#include "random_graph.h"
#include "ch14_compiler/compiler.h"
#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"
#include "ch13_mlir/mlir_export.h"
#include "ch04_passes/passes.h"
#include "ch05_quantize/quantize.h"
#include "ch12_runtime/runtime.h"

using namespace tnpu;

static std::vector<CompileOptions> all_options() {
  std::vector<CompileOptions> all;
  for (bool fuse : {false, true})
    for (bool double_buffer : {false, true})
      for (MemStrategy mem : {MemStrategy::Naive, MemStrategy::FirstFit, MemStrategy::GreedyBySize})
        for (SchedMode sched : {SchedMode::Serial, SchedMode::InOrder, SchedMode::List}) {
          CompileOptions o;
          o.fuse = fuse;
          o.double_buffer = double_buffer;
          o.memory = mem;
          o.sched = sched;
          all.push_back(o);
        }
  return all;
}

static void expect_bit_exact(const Graph& q, const CompileOptions& o, const std::vector<Tensor>& inputs,
                             const std::string& what) {
  CompileResult r = compile_int8_graph(q, o);
  Session session(r.program);
  for (const Tensor& x : inputs) {
    Tensor got = session.run(x);
    expect(max_abs_diff(got, run_graph(q, {x})) == 0, what + ": result differs from the interpreter");
  }
}

static void test_model(const std::string& name) {
  Graph g = load_tgraph("models/" + name + ".tgraph");
  optimize_graph(g);
  Graph q = quantize_graph(g, calibrate(g, load_idx_images("models/data/calib-images.idx", 8)));
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 2);
  for (const CompileOptions& o : all_options()) expect_bit_exact(q, o, images, name);
}

static void test_random_models(int first_seed, int last_seed) {
  int compiled = 0;
  for (int seed = first_seed; seed < last_seed; seed++) {
    RandomGraph r(seed);
    Graph g = r.make();
    const Shape shape = g.values[g.inputs[0]].shape;
    std::vector<Tensor> samples = {r.random_tensor(shape, 1), r.random_tensor(shape, 1)};
    optimize_graph(g);
    Graph q = quantize_graph(g, calibrate(g, samples));
    std::vector<CompileOptions> all = all_options();
    // A few option sets and scratchpad sizes per seed; together the seeds cover everything.
    for (int k = 0; k < 4; k++) {
      CompileOptions o = all[(seed * 7 + k * 9) % all.size()];
      o.hw.spm_bytes = (k % 2 == 0 ? 32 : 6) * 1024;
      try {
        expect_bit_exact(q, o, samples, "seed " + std::to_string(seed));
        compiled++;
      } catch (const std::exception& e) {
        // A scratchpad may honestly be too small for a layer. Everything else is a bug.
        if (std::string(e.what()).find("does not fit") == std::string::npos) throw;
      }
    }
  }
  std::printf("       %d of %d compilations fit into the scratchpad\n", compiled, (last_seed - first_seed) * 4);
  expect(compiled > (last_seed - first_seed) * 3, "most random models must compile");
}

static void test_program_file() {
  Graph g = load_tgraph("models/cnn.tgraph");
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 1);
  CompileResult r = compile_model(g, images, CompileOptions());
  save_program(r.program, temp_path("test_program.tnpu"));
  Program p = load_program(temp_path("test_program.tnpu"));
  expect(to_string(p) == to_string(r.program), "same program after a round trip");
  Session a(r.program), b(p);
  expect(max_abs_diff(a.run(images[0]), b.run(images[0])) == 0, "same result after a round trip");

  // A damaged file must give an error, never a crash.
  std::vector<uint8_t> bytes = read_binary_file(temp_path("test_program.tnpu"));
  for (size_t size : {size_t{0}, size_t{3}, size_t{40}, bytes.size() / 2, bytes.size() - 1}) {
    std::ofstream(temp_path("test_truncated.tnpu"), std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(size));
    expect_error([] { load_program(temp_path("test_truncated.tnpu")); }, "test_truncated.tnpu");
  }
}

static void test_too_small_scratchpad() {
  CompileOptions o;
  o.hw.spm_bytes = 512;
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 1);
  expect_error([&] { compile_model(load_tgraph("models/cnn.tgraph"), images, o); }, "does not fit");
}

static void test_options_help() {
  // The optimizations must actually pay off on the real model.
  std::vector<Tensor> images = load_idx_images("models/data/test-images.idx", 1);
  auto cycles = [&](bool fuse, bool db, SchedMode s) {
    CompileOptions o;
    o.fuse = fuse;
    o.double_buffer = db;
    o.sched = s;
    return simulate_timing(o.hw, compile_model(load_tgraph("models/cnn.tgraph"), images, o).program.instrs).total_cycles;
  };
  int64_t plain = cycles(false, false, SchedMode::Serial);
  int64_t fused = cycles(true, false, SchedMode::Serial);
  int64_t full = cycles(true, true, SchedMode::List);
  expect(fused < plain * 3 / 4, "fusion helps");
  expect(full < fused * 4 / 5, "pipelining helps");
}

static void test_published_numbers() {
  // The README and the lesson videos quote these numbers. A change that moves them is not
  // necessarily wrong, but it must not happen by accident.
  struct Expected { const char* model; int64_t cycles[5]; };
  std::vector<Expected> table = {{"mlp", {15595, 15391, 15391, 15391, 15374}},
                                 {"cnn", {68265, 44581, 44581, 42949, 31891}}};
  std::vector<Tensor> images = load_idx_images("models/data/calib-images.idx", 1);
  for (const Expected& e : table) {
    for (int step = 0; step < 5; step++) {
      CompileOptions o;
      o.fuse = step >= 1;
      o.memory = step >= 2 ? MemStrategy::GreedyBySize : MemStrategy::Naive;
      o.sched = step >= 4 ? SchedMode::List : step == 3 ? SchedMode::InOrder : SchedMode::Serial;
      o.double_buffer = step >= 4;
      Graph g = load_tgraph(std::string("models/") + e.model + ".tgraph");
      int64_t cycles = simulate_timing(o.hw, compile_model(g, images, o).program.instrs).total_cycles;
      expect(cycles == e.cycles[step], std::string(e.model) + " with " + std::to_string(step) + " optimizations takes " +
                                           std::to_string(cycles) + " cycles, published: " + std::to_string(e.cycles[step]));
    }
  }
}

static void test_mlir_text() {
  Graph g = load_tgraph("models/cnn.tgraph");
  optimize_graph(g);
  std::string text = export_mlir(g, true);
  expect(text.find("linalg.conv_2d_nhwc_fhwc") != std::string::npos, "has convolutions");
  expect(text.find("return %") != std::string::npos, "returns a value");
}

int main(int argc, char** argv) {
  // The random part is split into shards so that ctest can run them in parallel.
  if (argc == 3) {
    int first = std::stoi(argv[1]), last = std::stoi(argv[2]);
    return run_tests({{"random models are bit-exact, seeds " + std::string(argv[1]) + ".." + argv[2],
                       [=] { test_random_models(first, last); }}});
  }
  return run_tests({{"mlp is bit-exact with all 36 option sets", [] { test_model("mlp"); }},
                    {"cnn is bit-exact with all 36 option sets", [] { test_model("cnn"); }},
                    {"program file", test_program_file},
                    {"scratchpad too small", test_too_small_scratchpad},
                    {"optimizations pay off", test_options_help},
                    {"published cycle counts", test_published_numbers},
                    {"MLIR text", test_mlir_text}});
}
