// gpt_graph.h - Builds the computation graph of a GPT from its weights.
#pragma once

#include <string>
#include <vector>

#include "ch01_graph/graph.h"
#include "ch19_mini_gpt/gpt_weights.h"

namespace tnpu {

// Input: the embeddings of `tokens` tokens, [1, tokens, width].
// Output: for every token the scores of all possible next tokens, [1, tokens, vocab].
Graph build_gpt_graph(const GptWeights& w, int tokens);

// The pieces that a GPT consists of. Chapter 20 puts them together in a different way. All
// functions append nodes to `g` and return the id of the result.
class GptBuilder {
 public:
  GptBuilder(const std::string& name, const GptWeights& weights) : w(weights) { g.name = name; }

  const GptWeights& w;
  Graph g;

  int linear(const std::string& name, int x, const Tensor& weight, const Tensor& bias);
  int norm(const std::string& name, int x, const Tensor& gain, const Tensor& shift);
  // axis 1: `length` tokens, axis 2: `length` features.
  int slice(const std::string& name, int x, int axis, int begin, int length);
  // x with rows and columns swapped.
  int swap(const std::string& name, int x);
  // softmax(q * k^T / sqrt(depth)): how much every token looks at every other token.
  int attention_weights(const std::string& name, int q, int k);
  // Everything in layer `i` behind the heads: projection, residual connections, FFN.
  int finish_layer(int i, int x, const std::vector<int>& heads);
  // The last norm and the output layer.
  int scores(int x);
};

// Rows [begin, begin + count) of a weight matrix or a bias.
Tensor rows_of(const Tensor& t, int begin, int count);

}  // namespace tnpu
