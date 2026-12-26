// cached_gpt.h - A GPT that remembers K and V of all earlier tokens.
#pragma once

#include <vector>

#include "ch12_runtime/runtime.h"
#include "ch14_compiler/compiler.h"
#include "ch19_mini_gpt/gpt_weights.h"
#include "ch19_mini_gpt/text_generator.h"  // Sampling

namespace tnpu {

// A graph that processes `tokens` new tokens, while the caches have room for `context` tokens.
// Inputs:  x [1, tokens, width], and for every layer the caches of K [1, context, width] and
//          of V [1, width, context] (already transposed, see chapter 17).
// Outputs: the scores [1, tokens, vocab] if `with_scores`, and all updated caches.
Graph build_cached_gpt_graph(const GptWeights& w, int tokens, int context, bool with_scores);

// The two programs of a language model. They share weights and caches.
//   prefill: reads the prompt, `chunk` tokens at a time. Only fills the caches.
//   decode:  one token in, the scores of the next token out.
struct CachedPrograms {
  CompileResult prefill, decode;
  int chunk = 0, context = 0;
};
CachedPrograms compile_cached_gpt(const GptWeights& w, int context, int chunk, const std::vector<int>& text,
                                  const CompileOptions& o, const QuantOptions& quant = QuantOptions());

class CachedGenerator {
 public:
  CachedGenerator(const GptWeights& weights, const CachedPrograms& programs, const DeviceFactory& make = make_simulator)
      : weights_(weights), session_({programs.prefill.program, programs.decode.program}, make),
        chunk_(programs.chunk), context_(programs.context) {}

  // Forgets everything, reads a text and returns the scores of the next token.
  std::vector<float> start(const std::vector<int>& ids);
  // Adds one token. The caches must not be full.
  std::vector<float> next(int id);
  // Appends `count` tokens.
  std::vector<int> generate(std::vector<int> ids, int count, const Sampling& s);

  int position() const { return position_; }  // how many tokens are in the caches
  int64_t prefill_cycles() const { return prefill_cycles_; }
  int64_t decode_cycles() const { return decode_cycles_; }

 private:
  const GptWeights& weights_;
  Session session_;
  int chunk_, context_;
  int position_ = 0;
  int64_t prefill_cycles_ = 0, decode_cycles_ = 0;
};

}  // namespace tnpu
