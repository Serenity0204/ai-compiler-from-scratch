// perplexity.h - One number that says how well a language model predicts a text.
#pragma once

#include <string>
#include <vector>

#include "ch01_graph/graph.h"
#include "ch19_mini_gpt/gpt_weights.h"

namespace tnpu {

// Perplexity 50 means: on average, the model is as uncertain as if it had to guess among 50
// equally probable tokens. Smaller is better.
//   probabilities: what the model gave to the tokens that really came next.
double perplexity_of(const std::vector<double>& probabilities);

// Runs a graph from build_gpt_graph() (float or int8) on `windows` pieces of `ids`.
double measure_perplexity(const GptWeights& w, const Graph& g, const std::vector<int>& ids, int windows);

// WikiText is stored with extra spaces and marks ("1 @,@ 000 people ."). This makes it look like
// normal text again, which is what GPT-2 was trained on.
std::string natural_text(std::string text);

}  // namespace tnpu
