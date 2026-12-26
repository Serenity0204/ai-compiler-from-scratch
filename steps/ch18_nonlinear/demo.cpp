// Chapter 18 demo: integer softmax, and the first attention model that runs on the chip.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"
#include "ch12_runtime/runtime.h"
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

  Graph g = load_tgraph("models/lookup.tgraph");
  optimize_graph(g);
  std::mt19937 rng(1);
  std::vector<Tensor> samples;
  for (int i = 0; i < 32; i++) samples.push_back(random_lookup(rng).input);
  Graph q = quantize_graph(g, calibrate(g, samples));
  CompileResult r = compile_int8_graph(q, CompileOptions());

  std::printf("== 2. The compiled program ==\n");
  for (size_t i = 0; i < r.groups.size(); i++) {
    std::printf("  %-36s", group_name(q, r.groups[i]).c_str());
    for (size_t k = 0; k < r.program.instrs.size(); k++) {
      const Instr& in = r.program.instrs[k];
      if (r.group_of_instr[k] == static_cast<int>(i) && engine_of(in.op) != DMA) std::printf(" %s", opcode_name(in.op));
    }
    std::printf("\n");
  }
  Session session(r.program);

  std::printf("\n== 3. Where does each question look? ==\n");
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
  std::printf("== 4. Profile ==\n%s", format_stats(session.stats()).c_str());
  return 0;
}
