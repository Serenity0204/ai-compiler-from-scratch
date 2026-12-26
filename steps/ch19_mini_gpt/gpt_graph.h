// gpt_graph.h - Builds the computation graph of a GPT from its weights.
#pragma once

#include "ch01_graph/graph.h"
#include "ch19_mini_gpt/gpt_weights.h"

namespace tnpu {

// Input: the embeddings of `tokens` tokens, [1, tokens, width].
// Output: for every token the scores of all possible next tokens, [1, tokens, vocab].
Graph build_gpt_graph(const GptWeights& w, int tokens);

}  // namespace tnpu
