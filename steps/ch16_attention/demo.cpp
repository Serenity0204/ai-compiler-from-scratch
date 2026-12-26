// Chapter 16 demo: attention with numbers small enough to check by hand, then a trained model.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "ch02_import/importer.h"
#include "ch03_interpreter/interpreter.h"
#include "ch16_attention/attention.h"
#include "ch16_attention/lookup.h"

using namespace tnpu;

static const std::vector<std::string> kNames = {"A3", "D7", "D?"};

static void print_matrix(const char* title, const Matrix& m) {
  std::printf("%s\n", title);
  for (size_t t = 0; t < m.size(); t++) {
    std::printf("  %s [", kNames[t].c_str());
    for (float v : m[t]) std::printf(" %5.2f", v);
    std::printf(" ]\n");
  }
}

// Every row of x times the weights: one linear layer, applied to every token.
static Matrix project(const Matrix& x, const Matrix& weight) {
  Matrix out;
  for (const Vector& token : x) out.push_back(linear(token, weight, Vector(weight.size(), 0.0f)));
  return out;
}

int main() {
  std::printf("== 1. One head, by hand ==\n");
  Matrix x = {{1, 0, 3, 0}, {0, 1, 7, 0}, {0, 1, 0, 1}};
  print_matrix("x: is it A, is it D, the digit, is it a question", x);
  Matrix q = project(x, {{2, 0, 0, 0}, {0, 2, 0, 0}});
  Matrix k = project(x, {{2, 0, 0, -2}, {0, 2, 0, -2}});
  Matrix v = project(x, {{0, 0, 1, 0}, {0, 0, 0, 1}});
  print_matrix("Q: the letter I am looking for", q);
  print_matrix("K: the letter I can tell you about", k);
  print_matrix("V: what I tell you: the digit, is it a question", v);
  print_matrix("scores without a mask: Q * K^T / sqrt(2)", attention(q, k, v, false).scores);
  AttentionSteps one = attention(q, k, v, true);
  print_matrix("scores with the causal mask", one.scores);
  print_matrix("weights: softmax of every row", one.weights);
  print_matrix("output: the values, mixed", one.output);

  std::printf("\n== 2. A second head asks a different question ==\n");
  Matrix q2 = project(x, {{0, 0, 0, 2}, {0, 0, 0, 0}});    // "I am a question"
  Matrix k2 = project(x, {{2, 2, 0, -2}, {0, 0, 0, 0}});   // "I have a digit"
  AttentionSteps two = attention(q2, k2, v, true);
  print_matrix("weights of head 2", two.weights);
  print_matrix("output of head 2", two.output);
  Matrix joined;
  for (size_t t = 0; t < x.size(); t++) {
    joined.push_back(one.output[t]);
    joined[t].insert(joined[t].end(), two.output[t].begin(), two.output[t].end());
  }
  print_matrix("both heads side by side", joined);
  print_matrix("after the output matrix [1 0 -1 0]: digit of D minus the average", project(joined, {{1, 0, -1, 0}}));

  std::printf("\n== 3. Why divide by sqrt(d)? ==\n");
  std::printf("  random queries and keys, 8 tokens, average of 2000 rounds\n");
  std::printf("      d   typical score   biggest weight   the same after / sqrt(d)\n");
  std::mt19937 rng(0);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (int d : {4, 64, 1024}) {
    double square = 0, raw = 0, scaled = 0;
    const int kRounds = 2000, kTokens = 8;
    for (int round = 0; round < kRounds; round++) {
      Vector scores(kTokens), smaller(kTokens);
      for (int s = 0; s < kTokens; s++) {
        for (int i = 0; i < d; i++) scores[s] += normal(rng) * normal(rng);
        smaller[s] = scores[s] / std::sqrt(static_cast<float>(d));
        square += scores[s] * scores[s];
      }
      Vector p = softmax(scores), ps = softmax(smaller);
      raw += *std::max_element(p.begin(), p.end());
      scaled += *std::max_element(ps.begin(), ps.end());
    }
    std::printf("  %5d   %13.1f   %13.0f%%   %21.0f%%\n", d, std::sqrt(square / (kRounds * kTokens)),
                100 * raw / kRounds, 100 * scaled / kRounds);
  }

  std::printf("\n== 4. The table grows with the square of the length ==\n");
  for (long long tokens : {10LL, 100LL, 1000LL, 10000LL}) {
    std::printf("  %6lld tokens: %11lld scores per head\n", tokens, tokens * tokens);
  }

  std::printf("\n== 5. A trained model: where does each question look? ==\n");
  Graph g = load_tgraph("models/lookup.tgraph");
  std::vector<std::string> tokens = {"A3", "D7", "B?", "B1", "D?", "A?", "B?"};
  LookupSequence s = encode_lookup(tokens);
  std::map<int, Tensor> all = run_graph_all(g, {s.input});
  int weights = -1;
  for (const Node& n : g.nodes) {
    if (n.op == OpKind::CausalSoftmax) weights = n.output;
  }
  std::printf("          ");
  for (const std::string& t : tokens) std::printf("%5s", t.c_str());
  std::printf("   answer\n");
  for (size_t t = 0; t < tokens.size(); t++) {
    if (s.answers[t] < 0) continue;
    std::printf("  %-6s  ", tokens[t].c_str());
    for (size_t i = 0; i < tokens.size(); i++) {
      if (i > t) std::printf("    -");
      else std::printf("%4.0f%%", 100 * all.at(weights).f32[t * kLookupTokens + i]);
    }
    int a = lookup_answer(all.at(g.outputs[0]), static_cast<int>(t));
    std::printf("   %s\n", a == 10 ? "not known yet" : std::to_string(a).c_str());
  }
  return 0;
}
