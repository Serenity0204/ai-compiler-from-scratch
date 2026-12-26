// text_generator.h - Writes text with a compiled GPT, one token at a time.
#pragma once

#include <random>
#include <vector>

#include "ch05_quantize/quantize.h"
#include "ch12_runtime/runtime.h"
#include "ch14_compiler/compiler.h"
#include "ch19_mini_gpt/gpt_weights.h"

namespace tnpu {

// The most probable word is not always the best choice, see chapter 15.
struct Sampling {
  float temperature = 0.8f;  // 0: always the most probable token
  int top_k = 20;
  unsigned seed = 1;
};

// Runs graph passes, quantization and compilation. `text` is used to calibrate.
CompileResult compile_gpt(const GptWeights& w, int tokens, const std::vector<int>& text, const CompileOptions& o,
                          const QuantOptions& quant = QuantOptions());

// The simple way: for every new token, the whole text goes through the model again.
class TextGenerator {
 public:
  TextGenerator(const GptWeights& weights, const Program& program, const DeviceFactory& make = make_simulator)
      : weights_(weights), session_(program, make), window_(program.input_shape[1]) {}

  // The scores of all possible next tokens.
  std::vector<float> next_scores(const std::vector<int>& ids);
  // Appends `count` tokens.
  std::vector<int> generate(std::vector<int> ids, int count, const Sampling& s);

  int64_t total_cycles() const { return cycles_; }
  const SimStats& stats() const { return session_.stats(); }

 private:
  const GptWeights& weights_;
  Session session_;
  int window_;  // how many tokens the program looks at
  int64_t cycles_ = 0;
};

// Average surprise per token, in nats: how badly the model predicts a text. 0 would be perfect.
// scores is [1, tokens, vocab], and token t + 1 should be predicted from row t.
double average_loss(const Tensor& scores, const std::vector<int>& ids);

}  // namespace tnpu
