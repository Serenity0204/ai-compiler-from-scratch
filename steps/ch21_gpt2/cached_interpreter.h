// cached_interpreter.h - Runs a graph with KV caches in the interpreter, float32 or int8.
#pragma once

#include <map>
#include <vector>

#include "ch03_interpreter/interpreter.h"

namespace tnpu {

class CachedInterpreter {
 public:
  // The graph must come from build_cached_gpt_graph(..., with_scores = true).
  explicit CachedInterpreter(const Graph& graph) : graph_(graph) { reset(); }

  void reset() {
    graph_.position = 0;
    inputs_.assign(1, Tensor());
    for (size_t i = 1; i < graph_.inputs.size(); i++) {
      const Value& cache = graph_.values[graph_.inputs[i]];
      inputs_.push_back(make_tensor(cache.dtype, cache.shape));
    }
  }

  // Reads the embeddings of the next tokens and returns the scores.
  Tensor run(const Tensor& x) {
    inputs_[0] = x;
    std::map<int, Tensor> all = run_graph_all(graph_, inputs_);
    for (size_t i = 1; i < inputs_.size(); i++) inputs_[i] = std::move(all.at(graph_.outputs[i]));
    graph_.position += x.shape[1];
    return std::move(all.at(graph_.outputs[0]));
  }

  int position() const { return graph_.position; }

 private:
  Graph graph_;
  std::vector<Tensor> inputs_;  // x and the caches
};

}  // namespace tnpu
