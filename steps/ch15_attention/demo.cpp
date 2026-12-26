// Chapter 15 demo: attention, from one matrix product to a model that answers questions.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"
#include "ch12_runtime/runtime.h"
#include "ch15_attention/lookup.h"
#include "common/demo_util.h"

using namespace tnpu;

// Two tokens with three features each, times a 3 -> 2 weight matrix, on the convolution engine.
static void matrix_product_on_the_mxu() {
  std::printf("== 1. A matrix product is a 1x1 convolution ==\n");
  std::vector<int8_t> x = {1, 2, 3, 4, 5, 6}, w = {1, 0, 1, 0, 1, 0};
  int32_t params[6] = {0, 2, 1, 0, 2, 1};  // per output: bias 0, multiplier 2 / 2^1 = 1
  HwConfig hw;
  Simulator npu(hw, 256);
  npu.write_dram(0, x.data(), 6);
  npu.write_dram(16, w.data(), 6);
  npu.write_dram(32, params, 24);

  auto dma = [](Opcode op, int dram, int spm, int bytes) {
    Instr i;
    i.op = op;
    i.dram = dram;
    i.src = i.dst = spm;
    i.rows = 1;
    i.row_bytes = i.dram_stride = bytes;
    return i;
  };
  Instr conv;
  conv.op = Opcode::Conv;
  conv.src2 = 16;
  conv.params = 32;
  conv.dst = 64;
  conv.in_h = conv.out_h = 2;  // tokens
  conv.in_w = conv.out_w = 1;
  conv.in_c = 3;               // input features
  conv.out_c = 2;              // output features
  std::vector<Instr> program = {dma(Opcode::DmaLoad, 0, 0, 6), dma(Opcode::DmaLoad, 16, 16, 6),
                                dma(Opcode::DmaLoad, 32, 32, 24), conv, dma(Opcode::DmaStore, 64, 64, 4)};
  npu.run(program);
  int8_t y[4];
  npu.read_dram(64, y, 4);
  std::printf("  %s\n", to_string(conv).c_str());
  std::printf("  token 0: %d %d\n  token 1: %d %d\n\n", y[0], y[1], y[2], y[3]);
}

static void integer_softmax() {
  std::printf("== 2. Softmax without floating point ==\n");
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
  matrix_product_on_the_mxu();
  integer_softmax();

  std::printf("== 3. The graph, before and after optimization ==\n");
  Graph g = load_tgraph("models/lookup.tgraph");
  std::printf("%s", to_string(g).c_str());
  std::vector<std::string> log = optimize_graph(g);
  for (const std::string& line : log) std::printf("  %s\n", line.c_str());
  std::printf("%s\n", to_string(g).c_str());

  std::mt19937 rng(1);
  std::vector<Tensor> samples;
  for (int i = 0; i < 32; i++) samples.push_back(random_lookup(rng).input);
  Graph q = quantize_graph(g, calibrate(g, samples));
  CompileResult r = compile_int8_graph(q, CompileOptions());

  std::printf("== 4. The compiled program ==\n");
  for (size_t i = 0; i < r.groups.size(); i++) {
    std::printf("  %-36s", group_name(q, r.groups[i]).c_str());
    for (size_t k = 0; k < r.program.instrs.size(); k++) {
      const Instr& in = r.program.instrs[k];
      if (r.group_of_instr[k] == static_cast<int>(i) && engine_of(in.op) != DMA) std::printf(" %s", opcode_name(in.op));
    }
    std::printf("\n");
  }
  Session session(r.program);

  std::printf("\n== 5. Where does each question look? ==\n");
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
  std::printf("== 6. Profile ==\n%s", format_stats(session.stats()).c_str());
  return 0;
}
