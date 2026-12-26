#include "ch22_llm_quant/perplexity.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "ch03_interpreter/interpreter.h"

namespace tnpu {

double perplexity_of(const std::vector<double>& probabilities) {
  double sum = 0;
  for (double p : probabilities) sum += std::log(p);
  return std::exp(-sum / static_cast<double>(probabilities.size()));
}

double measure_perplexity(const GptWeights& w, const Graph& g, const std::vector<int>& ids, int windows) {
  int length = g.values[g.inputs[0]].shape[1];
  check(static_cast<size_t>(windows) * static_cast<size_t>(length) <= ids.size(), "measure_perplexity: the text is too short");
  std::vector<double> probabilities;
  for (int i = 0; i < windows; i++) {
    std::vector<int> part(ids.begin() + int64_t{i} * length, ids.begin() + int64_t{i + 1} * length);
    Tensor scores = run_graph(g, {embed_tokens(w, part, 0, length)});
    for (int t = 0; t + 1 < length; t++) {  // the scores of token t predict token t + 1
      const float* row = &scores.f32[int64_t{t} * w.vocab];
      double best = *std::max_element(row, row + w.vocab), sum = 0;
      for (int v = 0; v < w.vocab; v++) sum += std::exp(row[v] - best);
      probabilities.push_back(std::max(1e-300, std::exp(row[part[static_cast<size_t>(t) + 1]] - best) / sum));
    }
  }
  return perplexity_of(probabilities);
}

std::string natural_text(std::string text) {
  const std::vector<std::pair<std::string, std::string>> changes = {
      {" @-@ ", "-"}, {" @,@ ", ","}, {" @.@ ", "."}, {"<unk>", "it"}, {" n't", "n't"}, {" 's", "'s"},
      {" .", "."},    {" ,", ","},    {" ;", ";"},    {" :", ":"},     {" !", "!"},     {" ?", "?"},
      {" )", ")"},    {"( ", "("}};
  for (const auto& change : changes) {
    std::string out;
    size_t at = 0;
    for (size_t hit; (hit = text.find(change.first, at)) != std::string::npos; at = hit + change.first.size()) {
      out.append(text, at, hit - at);
      out += change.second;
    }
    text = out + text.substr(at);
  }
  return text;
}

}  // namespace tnpu
