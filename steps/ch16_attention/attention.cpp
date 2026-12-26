#include "ch16_attention/attention.h"

#include <cmath>

namespace tnpu {

AttentionSteps attention(const Matrix& q, const Matrix& k, const Matrix& v, bool causal) {
  size_t tokens = q.size();
  float root = std::sqrt(static_cast<float>(q[0].size()));
  AttentionSteps r;
  for (size_t t = 0; t < tokens; t++) {
    size_t visible = causal ? t + 1 : tokens;

    // Step 1: compare my query with every key I may see.
    Vector scores;
    for (size_t s = 0; s < visible; s++) scores.push_back(dot(q[t], k[s]) / root);

    // Step 2: turn the scores into shares that add up to 1. The future gets 0.
    Vector weights = softmax(scores);
    weights.resize(tokens, 0.0f);

    // Step 3: mix the values.
    Vector mixed(v[0].size(), 0.0f);
    for (size_t s = 0; s < visible; s++) {
      for (size_t i = 0; i < mixed.size(); i++) mixed[i] += weights[s] * v[s][i];
    }

    r.scores.push_back(scores);
    r.weights.push_back(weights);
    r.output.push_back(mixed);
  }
  return r;
}

// The columns [first, first + count) of a matrix.
static Matrix columns(const Matrix& m, size_t first, size_t count) {
  Matrix out;
  for (const Vector& row : m) out.push_back(Vector(row.begin() + first, row.begin() + first + count));
  return out;
}

Matrix multi_head_attention(const Matrix& x, const Attention& w, std::vector<Matrix>* looks_at) {
  // One matrix computes Q, K and V side by side: [ Q | K | V ].
  Matrix qkv;
  for (const Vector& token : x) qkv.push_back(linear(token, w.qkv, w.qkv_bias));

  size_t width = x[0].size(), depth = width / w.heads;  // every head gets its share of the columns
  Matrix joined(x.size());
  for (int h = 0; h < w.heads; h++) {
    Matrix q = columns(qkv, h * depth, depth);
    Matrix k = columns(qkv, width + h * depth, depth);
    Matrix v = columns(qkv, 2 * width + h * depth, depth);
    AttentionSteps a = attention(q, k, v, true);
    if (looks_at != nullptr) looks_at->push_back(a.weights);
    for (size_t t = 0; t < x.size(); t++) {  // concatenate the heads
      joined[t].insert(joined[t].end(), a.output[t].begin(), a.output[t].end());
    }
  }

  Matrix out;
  for (const Vector& token : joined) out.push_back(linear(token, w.proj, w.proj_bias));
  return out;
}

}  // namespace tnpu
