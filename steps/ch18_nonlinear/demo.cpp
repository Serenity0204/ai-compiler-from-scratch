// Chapter 18 demo: softmax, Gelu and LayerNorm with integers, and the first attention model on the chip.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"
#include "ch12_runtime/runtime.h"
#include "ch15_transformer/tiny_gpt.h"
#include "ch16_attention/lookup.h"
#include "common/demo_util.h"

using namespace tnpu;

static void integer_softmax() {
  std::printf("== 1. Softmax without floating point ==\n");
  const float scale = 0.05f;
  std::vector<int8_t> scores = {40, 60, 20, 90};
  std::vector<int32_t> table = make_exp_table(scale);
  std::vector<int8_t> p(4);
  softmax_row_i8(scores.data(), 4, 3, table.data(), p.data());  // the 4th token is the future
  double sum = 0;
  for (int i = 0; i < 3; i++) sum += std::exp(scale * scores[i]);
  std::printf("  score   difference   table entry   int8 result   = real   exact softmax\n");
  for (int i = 0; i < 3; i++) {
    std::printf("  %5d   %10d   %11d   %11d   %6.3f   %13.3f\n", scores[i], 60 - scores[i], table[60 - scores[i]],
                p[i], p[i] / 127.0, std::exp(scale * scores[i]) / sum);
  }
  std::printf("  %5d       (masked)                 %11d   %6.3f   %13.3f\n\n", scores[3], p[3], 0.0, 0.0);
}

// Quantizes a graph with one node, so that we see the table the compiler prepares.
static Tensor table_of(OpKind op, const std::vector<Tensor>& constants, const Tensor& x, float scale_in, float scale_out) {
  Graph g;
  std::vector<int> inputs = {g.add_input("x", x.shape)};
  for (const Tensor& t : constants) inputs.push_back(g.add_constant("c", t));
  g.outputs.push_back(g.add_node(op, "y", inputs));
  Graph q = quantize_graph(g, {{inputs[0], scale_in * 127}, {g.outputs[0], scale_out * 127}});
  return q.values[q.nodes[1].inputs[1]].data;
}

static void gelu_by_table() {
  std::printf("== 2. Gelu: a table with every possible answer ==\n");
  Tensor table = table_of(OpKind::Gelu, {}, make_tensor(DType::F32, {1, 1}), 0.05f, 0.05f);
  std::printf("  input   = real   table entry   = real   exact Gelu\n");
  for (int x : {-128, -40, -10, 0, 10, 40, 127}) {
    float real = 0.05f * static_cast<float>(x);
    std::printf("  %5d   %6.2f   %11d   %6.2f   %10.3f\n", x, real, table.i8[x + 128], 0.05 * table.i8[x + 128], gelu(real));
  }
  std::printf("  size of the table: %d bytes\n\n", static_cast<int>(table.bytes()));
}

static void integer_layer_norm() {
  std::printf("== 3. LayerNorm without floating point ==\n");
  std::vector<int8_t> x = {1, 3, 5, 7}, y(4);
  int n = 4, s1 = 0, s2 = 0;
  for (int v : x) {
    s1 += v;
    s2 += v * v;
  }
  int root2 = n * s2 - s1 * s1;
  std::printf("  x = [1 3 5 7]   N = %d   S1 = %d   S2 = %d\n", n, s1, s2);
  std::printf("  N x S2 - S1 x S1 = %d   root = %.3f\n", root2, std::sqrt(root2));
  Tensor table = table_of(OpKind::LayerNorm, {make_f32({4}, {1, 1, 1, 1}), make_f32({4}, {0, 0, 0, 0})},
                          make_tensor(DType::F32, {1, 4}), 1.0f, 0.02f);
  layer_norm_row_i8(x.data(), n, table.i32.data(), y.data());
  std::vector<float> exact = layer_norm({1, 3, 5, 7}, {1, 1, 1, 1}, {0, 0, 0, 0});
  std::printf("  x   N x x - S1   / root   int8 result   = real   exact\n");
  for (int c = 0; c < n; c++) {
    std::printf("  %d   %10d   %6.3f   %11d   %6.2f   %5.3f\n", x[c], n * x[c] - s1, (n * x[c] - s1) / std::sqrt(root2),
                y[c], 0.02 * y[c], exact[c]);
  }
  // Many random rows: how far is the integer version from the exact one?
  std::mt19937 rng(7);
  double worst = 0;
  for (int round = 0; round < 1000; round++) {
    std::vector<int8_t> row(64), out(64);
    std::vector<float> real(64), one(64, 1.0f), zero(64, 0.0f);
    for (int i = 0; i < 64; i++) {
      row[i] = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
      real[i] = 0.1f * row[i];
    }
    std::vector<int32_t> t = make_layer_norm_table(one, zero, 1e-5f, {0.1f}, {0.02f});
    layer_norm_row_i8(row.data(), 64, t.data(), out.data());
    std::vector<float> e = layer_norm(real, one, zero);
    for (int i = 0; i < 64; i++) worst = std::max(worst, std::fabs(out[i] - e[i] / 0.02));
  }
  std::printf("  1000 random rows of 64 numbers: at most %.3f steps away from the exact result\n\n", worst);
}

static void price_list() {
  std::printf("== 4. What do the new instructions cost? (32 tokens x 128 features) ==\n");
  HwConfig hw;
  Instr in;
  in.in_h = in.out_h = 32;
  in.in_w = in.out_w = 1;
  in.in_c = in.out_c = 128;
  for (Opcode op : {Opcode::VecAdd, Opcode::VecLookup, Opcode::VecSoftmax, Opcode::VecLayerNorm, Opcode::Conv}) {
    in.op = op;
    std::printf("  %-8s %5lld cycles\n", opcode_name(op), static_cast<long long>(instr_cycles(hw, in)));
  }
  std::printf("\n");
}

static void ask(Session& session, const Graph& q, const std::vector<std::string>& tokens) {
  LookupSequence s = encode_lookup(tokens);
  Tensor out = session.run(s.input);
  // The attention weights stay inside the chip. The interpreter shows what they are.
  int weights = -1;
  for (const Node& n : q.nodes) {
    if (n.op == OpKind::CausalSoftmax) weights = n.output;
  }
  Tensor w = run_graph_all(q, {s.input}).at(weights);
  std::printf("          ");
  for (const std::string& t : tokens) std::printf("%5s", t.c_str());
  std::printf("   answer\n");
  for (size_t t = 0; t < tokens.size(); t++) {
    if (s.answers[t] < 0) continue;
    std::printf("  %-6s  ", tokens[t].c_str());
    for (size_t i = 0; i < tokens.size(); i++) {
      if (i > t) std::printf("    -");
      else std::printf("%4d%%", static_cast<int>(std::lround(w.i8[t * kLookupTokens + i] / 1.27)));
    }
    int a = lookup_answer(out, static_cast<int>(t));
    std::printf("   %s\n", a == 10 ? "not known yet" : std::to_string(a).c_str());
  }
  std::printf("\n");
}

int main() {
  integer_softmax();
  gelu_by_table();
  integer_layer_norm();
  price_list();

  Graph g = load_tgraph("models/lookup.tgraph");
  optimize_graph(g);
  std::mt19937 rng(1);
  std::vector<Tensor> samples;
  for (int i = 0; i < 32; i++) samples.push_back(random_lookup(rng).input);
  Graph q = quantize_graph(g, calibrate(g, samples));
  CompileResult r = compile_int8_graph(q, CompileOptions());

  std::printf("== 5. The compiled program ==\n");
  for (size_t i = 0; i < r.groups.size(); i++) {
    std::printf("  %-36s", group_name(q, r.groups[i]).c_str());
    for (size_t k = 0; k < r.program.instrs.size(); k++) {
      const Instr& in = r.program.instrs[k];
      if (r.group_of_instr[k] == static_cast<int>(i) && engine_of(in.op) != DMA) std::printf(" %s", opcode_name(in.op));
    }
    std::printf("\n");
  }
  Session session(r.program);

  std::printf("\n== 6. Where does each question look? ==\n");
  ask(session, q, {"A3", "D7", "B?", "B1", "D?", "A?", "B?"});

  const int kSequences = 200;
  int questions = 0, right = 0, exact = 0;
  for (int i = 0; i < kSequences; i++) {
    LookupSequence s = random_lookup(rng);
    Tensor out = session.run(s.input);
    exact += max_abs_diff(out, run_graph(q, {s.input})) == 0;
    for (int t = 0; t < kLookupTokens; t++) {
      if (s.answers[t] < 0) continue;
      questions++;
      right += lookup_answer(out, t) == s.answers[t];
    }
  }
  std::printf("  %d new sequences: %d of %d questions right, %d of %d bit-exact\n\n", kSequences, right, questions,
              exact, kSequences);
  std::printf("== 7. Profile ==\n%s\n", format_stats(session.stats()).c_str());

  std::printf("== 8. The optimizations of the basic part, switched on one by one ==\n");
  CompileOptions o;
  o.fuse = o.double_buffer = false;
  o.memory = MemStrategy::Naive;
  o.sched = SchedMode::Serial;
  auto row = [&](const char* name) {
    CompileResult c = compile_int8_graph(q, o);
    SimStats t = simulate_timing(o.hw, c.program.instrs);
    std::printf("  %-36s %5lld cycles  %6lld B of traffic  %6lld B of activations\n", name,
                static_cast<long long>(t.total_cycles), static_cast<long long>(t.dram_read_bytes + t.dram_write_bytes),
                static_cast<long long>(c.arena_bytes));
  };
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
  return 0;
}
