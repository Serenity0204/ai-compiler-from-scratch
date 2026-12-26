// passes.h - Graph-level optimizations.
//
// A pass is a function that rewrites a Graph and returns true if it changed anything.
// Every pass must preserve the meaning of the program.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "ch01_graph/graph.h"

namespace tnpu {

bool eliminate_identity(Graph& g);        // Identity(x) -> x
bool constant_fold(Graph& g);             // op(constants) -> constant
bool common_subexpression(Graph& g);      // two equal computations -> one
bool dead_code(Graph& g);                 // remove nodes whose result is never used
bool fold_conv_batchnorm(Graph& g);       // BatchNorm(Conv(x)) -> Conv'(x)
bool convert_layout_to_nhwc(Graph& g);    // wrap 4-D ops in Transposes, switch them to NHWC
bool simplify_transposes(Graph& g);       // cancel, merge and absorb Transposes
bool absorb_flatten_into_gemm(Graph& g);  // Gemm(Flatten(x)) -> Gemm(x)
bool move_value_bias(Graph& g);           // A * (V + b) -> A * V + b, see chapter 19

struct Pass {
  std::string name;
  std::function<bool(Graph&)> run;
};

class PassManager {
 public:
  void add(const std::string& name, const std::function<bool(Graph&)>& run);
  // Runs all passes in order, again and again, until none of them changes the graph.
  // Verifies the graph after every pass. Returns the number of rounds.
  int run_to_fixpoint(Graph& g);
  // One line per pass that changed something: "pass-name: 17 -> 12 nodes".
  const std::vector<std::string>& log() const { return log_; }

 private:
  std::vector<Pass> passes_;
  std::vector<std::string> log_;
};

// The standard pipeline. Returns the log of the passes that had an effect.
std::vector<std::string> optimize_graph(Graph& g);

}  // namespace tnpu
