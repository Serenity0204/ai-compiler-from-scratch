// attention.h - Attention in plain C++, with every intermediate result kept for inspection.
#pragma once

#include "ch15_transformer/tiny_gpt.h"

namespace tnpu {

struct AttentionSteps {
  Matrix scores;   // [t][s]: how well the query of token t matches the key of token s, / sqrt(d)
  Matrix weights;  // the same after softmax: every row adds up to 1
  Matrix output;   // [t]: the values, mixed according to row t of the weights
};

// One head. Q, K and V have one row per token.
// With `causal`, token t cannot see the tokens after it.
AttentionSteps attention(const Matrix& q, const Matrix& k, const Matrix& v, bool causal);

}  // namespace tnpu
