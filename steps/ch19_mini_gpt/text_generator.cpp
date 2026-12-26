#include "ch19_mini_gpt/text_generator.h"

#include <algorithm>
#include <cmath>

#include "ch04_passes/passes.h"
#include "ch05_quantize/quantize.h"
#include "ch15_transformer/tiny_gpt.h"  // pick_word()
#include "ch19_mini_gpt/gpt_graph.h"

namespace tnpu {

CompileResult compile_gpt(const GptWeights& w, int tokens, const std::vector<int>& text, const CompileOptions& o,
                          const QuantOptions& quant) {
  std::vector<Tensor> samples;
  for (size_t at = 0; at + static_cast<size_t>(tokens) <= text.size(); at += static_cast<size_t>(tokens)) {
    samples.push_back(embed_tokens(w, {text.begin() + at, text.begin() + at + tokens}, 0, tokens));
  }
  Graph g = build_gpt_graph(w, tokens);
  optimize_graph(g);
  return compile_int8_graph(quantize_graph(g, measure_ranges(g, samples, quant)), o);
}

std::vector<float> TextGenerator::next_scores(const std::vector<int>& ids) {
  check(!ids.empty(), "the text must not be empty");
  // The model has a fixed number of positions. A longer text loses its beginning.
  size_t first = ids.size() > static_cast<size_t>(window_) ? ids.size() - static_cast<size_t>(window_) : 0;
  std::vector<int> recent(ids.begin() + static_cast<int64_t>(first), ids.end());
  // A shorter text is filled up with zeros at the end. That is harmless: no token looks ahead.
  Tensor scores = session_.run(embed_tokens(weights_, recent, 0, window_));
  cycles_ += session_.stats().total_cycles;
  auto row = scores.f32.begin() + static_cast<int64_t>(recent.size() - 1) * weights_.vocab;
  return std::vector<float>(row, row + weights_.vocab);
}

std::vector<int> TextGenerator::generate(std::vector<int> ids, int count, const Sampling& s) {
  std::mt19937 rng(s.seed);
  for (int i = 0; i < count; i++) ids.push_back(pick_word(next_scores(ids), s.temperature, s.top_k, rng));
  return ids;
}

double average_loss(const Tensor& scores, const std::vector<int>& ids) {
  int vocab = scores.shape.back();
  double loss = 0;
  for (size_t t = 0; t + 1 < ids.size(); t++) {
    const float* row = &scores.f32[t * static_cast<size_t>(vocab)];
    double biggest = *std::max_element(row, row + vocab), sum = 0;
    for (int i = 0; i < vocab; i++) sum += std::exp(row[i] - biggest);
    loss += std::log(sum) - (row[ids[t + 1]] - biggest);  // -log(probability of the right token)
  }
  return loss / static_cast<double>(ids.size() - 1);
}

}  // namespace tnpu
