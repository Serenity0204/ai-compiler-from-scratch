// Chapter 19 demo: compile a complete GPT and let it write Shakespeare.
#include <cstdio>
#include <map>

#include "ch03_interpreter/interpreter.h"
#include "ch08_memory/views.h"
#include "ch19_mini_gpt/characters.h"
#include "ch19_mini_gpt/gpt_graph.h"
#include "ch19_mini_gpt/text_generator.h"
#include "common/demo_util.h"

using namespace tnpu;

static std::string counts(const Graph& g) {
  std::map<std::string, int> n;
  for (const Node& node : g.nodes) n[op_name(node.op)]++;
  std::string s;
  for (const auto& e : n) s += "  " + std::to_string(e.second) + " " + e.first;
  return s;
}

// Two tokens with four features, two heads: small enough to draw on paper.
static void views_by_hand() {
  std::printf("== 1. Two heads share one piece of memory ==\n");
  Graph g;
  int q = g.add_input("q", {1, 2, 4});
  std::vector<int> parts;
  for (int h = 0; h < 2; h++) {
    Attrs a;
    a.axis = 2;
    a.begin = h * 2;
    a.length = 2;
    int s = g.add_node(OpKind::Slice, "head" + std::to_string(h) + ".q", {q}, a);
    parts.push_back(g.add_node(OpKind::Relu, "head" + std::to_string(h) + ".result", {s}));
  }
  g.outputs.push_back(g.add_node(OpKind::Concat, "all", parts));
  assign_views(g);
  for (const Value& v : g.values) {
    if (v.view_of < 0) {
      std::printf("  %-13s owns 8 bytes\n", v.name.c_str());
    } else {
      int at = static_cast<int>(v.view_offset);
      std::printf("  %-13s view of %-4s row 0 at +%d, row 1 at +%d\n", v.name.c_str(), g.values[v.view_of].name.c_str(), at,
                  at + v.view_stride);
    }
  }
  std::printf("\n");
}

static void bias_by_hand() {
  std::printf("== 2. The bias of V may be added later ==\n");
  double a[2] = {0.25, 0.75}, v[2] = {2, 6}, b = 10;
  std::printf("  A * (V + b) = 0.25 x 12 + 0.75 x 16 = %.0f\n", a[0] * (v[0] + b) + a[1] * (v[1] + b));
  std::printf("  A * V + b   = 0.25 x 2 + 0.75 x 6 + 10 = %.0f\n\n", a[0] * v[0] + a[1] * v[1] + b);
}

int main() {
  views_by_hand();
  bias_by_hand();

  GptWeights w = load_gpt("models/mini_gpt.tgpt");
  Characters characters("models/mini_gpt.vocab");
  std::vector<int> text = characters.encode(read_text_file("models/mini_gpt.valid.txt"));
  int t = w.context;

  std::printf("== 3. The graph passes ==\n");
  std::printf("  %d layers, %d heads, width %d, context %d, %d characters\n", static_cast<int>(w.layers.size()), w.heads,
              w.width, w.context, w.vocab);
  Graph g = build_gpt_graph(w, t);
  std::printf("  before:%s\n", counts(g).c_str());
  for (const std::string& line : optimize_graph(g)) std::printf("    %s\n", line.c_str());
  std::printf("  after: %s\n\n", counts(g).c_str());

  std::printf("== 4. float32 against int8 ==\n");
  std::vector<int> calibration(text.begin(), text.begin() + 16 * t);
  CompileOptions o;
  CompileResult r = compile_gpt(w, t, calibration, o);
  Session session(r.program);
  double loss_f32 = 0, loss_i8 = 0;
  int exact = 0, windows = 16;
  for (int i = 0; i < windows; i++) {
    auto at = text.begin() + (100 + i) * t;  // text that was not used for calibration
    std::vector<int> ids(at, at + t);
    Tensor x = embed_tokens(w, ids, 0, t), y = session.run(x);
    loss_f32 += average_loss(run_graph(g, {x}), ids) / windows;
    loss_i8 += average_loss(y, ids) / windows;
    exact += max_abs_diff(y, run_graph(r.graph, {x})) == 0;
  }
  std::printf("  average loss: float32 %.3f, int8 %.3f. A model that knows nothing: %.3f\n", loss_f32, loss_i8,
              std::log(static_cast<double>(w.vocab)));
  std::printf("  %d of %d windows are bit-exact with the interpreter\n\n", exact, windows);

  std::printf("== 5. The optimizations, switched on one by one ==\n");
  auto row = [&](const char* name) {
    CompileResult c = compile_int8_graph(r.graph, o);
    SimStats s = timing(c);
    std::printf("  %-36s %7lld cycles  %7lld B of traffic  %6lld B of activations\n", name,
                static_cast<long long>(s.total_cycles), static_cast<long long>(s.dram_read_bytes + s.dram_write_bytes),
                static_cast<long long>(c.arena_bytes));
  };
  o = options(false, false, MemStrategy::Naive, SchedMode::Serial);
  row("nothing");
  o.fuse = true;
  row("+ fusion");
  o.memory = MemStrategy::GreedyBySize;
  row("+ memory planning");
  o.sched = SchedMode::InOrder;
  row("+ engines in parallel");
  o.double_buffer = true;
  o.sched = SchedMode::List;
  row("+ double buffering, list scheduling");

  // Without views, every Slice and Concat would be a copy: load the piece, store it elsewhere.
  Hwc whole = {t, 1, w.width}, piece = {t, 1, w.width / w.heads};
  int64_t copy = instr_cycles(o.hw, dma_shape(true, whole, {0, t, 0, piece.c})) +
                 instr_cycles(o.hw, dma_shape(false, piece, {0, t, 0, piece.c}));
  int copies = static_cast<int>(w.layers.size()) * w.heads * 4;  // Q, K, V and the result of every head
  std::printf("  copying instead of views: %d more copies, %lld more cycles\n", copies, static_cast<long long>(copies * copy));

  std::printf("\n== 6. Where does the time go? ==\n%s", format_stats(session.stats()).c_str());
  std::printf("  %d instructions, %d groups\n\n", static_cast<int>(r.program.instrs.size()), static_cast<int>(r.groups.size()));

  std::printf("== 7. The compiled model writes ==\n");
  TextGenerator writer(w, r.program);
  std::string prompt = "ROMEO:\n";
  std::vector<int> ids = writer.generate(characters.encode(prompt), 200, Sampling());
  std::printf("%s\n\n", characters.decode(ids).c_str());
  std::printf("  200 characters, %lld cycles per character\n", static_cast<long long>(writer.total_cycles() / 200));
  return 0;
}
