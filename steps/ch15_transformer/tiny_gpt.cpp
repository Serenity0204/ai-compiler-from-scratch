#include "ch15_transformer/tiny_gpt.h"

#include <algorithm>
#include <cmath>
#include <fstream>

#include "ch01_graph/tensor.h"  // check()

namespace tnpu {

// ---------------------------------------------------------------- the parts

float dot(const Vector& a, const Vector& b) {
  float sum = 0;
  for (size_t i = 0; i < a.size(); i++) sum += a[i] * b[i];
  return sum;
}

Vector add(const Vector& a, const Vector& b) {
  Vector out = a;
  for (size_t i = 0; i < a.size(); i++) out[i] += b[i];
  return out;
}

Vector linear(const Vector& x, const Matrix& weight, const Vector& bias) {
  Vector out;
  for (size_t i = 0; i < weight.size(); i++) out.push_back(dot(weight[i], x) + bias[i]);
  return out;
}

Vector layer_norm(const Vector& x, const Vector& gain, const Vector& shift) {
  float n = static_cast<float>(x.size());
  float mean = 0, variance = 0;
  for (float v : x) mean += v / n;
  for (float v : x) variance += (v - mean) * (v - mean) / n;
  Vector out;
  for (size_t i = 0; i < x.size(); i++) {
    out.push_back((x[i] - mean) / std::sqrt(variance + 1e-5f) * gain[i] + shift[i]);
  }
  return out;
}

float gelu(float x) { return x * 0.5f * (1.0f + std::erf(x / std::sqrt(2.0f))); }

Vector feed_forward(const Vector& x, const FeedForward& w) {
  Vector h = linear(x, w.up, w.up_bias);  // 4 times wider
  for (float& v : h) v = gelu(v);
  return linear(h, w.down, w.down_bias);  // back to the old width
}

Vector softmax(const Vector& scores, float temperature) {
  float biggest = *std::max_element(scores.begin(), scores.end());
  Vector p;
  float sum = 0;
  for (float s : scores) {
    p.push_back(std::exp((s - biggest) / temperature));
    sum += p.back();
  }
  for (float& v : p) v /= sum;
  return p;
}

// ---------------------------------------------------------------- the model

Matrix run_block(const Matrix& x, const Block& b, std::vector<Matrix>* looks_at) {
  Matrix normed;
  for (const Vector& token : x) normed.push_back(layer_norm(token, b.norm1_gain, b.norm1_shift));
  Matrix found = multi_head_attention(normed, b.attention, looks_at);  // tokens talk to each other

  Matrix out;
  for (size_t t = 0; t < x.size(); t++) {
    Vector h = add(x[t], found[t]);                                                     // residual 1
    Vector thought = feed_forward(layer_norm(h, b.norm2_gain, b.norm2_shift), b.ffn);   // each alone
    out.push_back(add(h, thought));                                                     // residual 2
  }
  return out;
}

int TinyGpt::id_of(const std::string& word) const {
  auto it = std::find(words.begin(), words.end(), word);
  check(it != words.end(), "the word '" + word + "' is not in the vocabulary");
  return static_cast<int>(it - words.begin());
}

Matrix embed(const TinyGpt& m, const std::vector<int>& ids) {
  check(!ids.empty() && static_cast<int>(ids.size()) <= m.context, "the text is empty or too long");
  Matrix x;
  for (size_t t = 0; t < ids.size(); t++) x.push_back(add(m.token_table[ids[t]], m.position_table[t]));
  return x;
}

Vector next_word_scores(const TinyGpt& m, const std::vector<int>& ids) {
  Matrix x = embed(m, ids);
  for (const Block& b : m.blocks) x = run_block(x, b);
  Vector last = layer_norm(x.back(), m.norm_gain, m.norm_shift);  // only the last token is asked
  Vector scores;
  for (const Vector& word : m.token_table) scores.push_back(dot(last, word));
  return scores;
}

int pick_word(const Vector& scores, float temperature, int top_k, std::mt19937& rng) {
  std::vector<int> order;
  for (size_t i = 0; i < scores.size(); i++) order.push_back(static_cast<int>(i));
  std::sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
  if (temperature <= 0) return order[0];  // no luck involved: always the best word

  order.resize(std::min<size_t>(order.size(), static_cast<size_t>(std::max(top_k, 1))));
  Vector kept;
  for (int id : order) kept.push_back(scores[id]);
  Vector p = softmax(kept, temperature);
  float r = static_cast<float>(rng()) / 4294967296.0f;  // a random number in [0, 1)
  for (size_t i = 0; i < p.size(); i++) {
    r -= p[i];
    if (r < 0) return order[i];
  }
  return order.back();
}

std::vector<int> generate(const TinyGpt& m, std::vector<int> ids, float temperature, int top_k,
                          std::mt19937& rng) {
  int end = m.id_of("。");
  while (static_cast<int>(ids.size()) < m.context && ids.back() != end) {
    ids.push_back(pick_word(next_word_scores(m, ids), temperature, top_k, rng));
  }
  return ids;
}

// ---------------------------------------------------------------- loading

static Matrix read_matrix(std::ifstream& in, const std::string& expected_name) {
  std::string name;
  int rows = 0, cols = 0;
  in >> name >> rows >> cols;
  check(in && name == expected_name && rows > 0 && cols > 0 && rows < 1000 && cols < 1000,
        "expected the weights '" + expected_name + "', found '" + name + "'");
  Matrix m(rows, Vector(cols));
  for (Vector& row : m)
    for (float& v : row) in >> v;
  check(static_cast<bool>(in), "the weights '" + name + "' are incomplete");
  return m;
}

TinyGpt load_tiny_gpt(const std::string& path) {
  std::ifstream in(path);
  check(static_cast<bool>(in), "cannot open " + path);
  TinyGpt m;
  std::string label;
  int count = 0, heads = 0, layers = 0;
  in >> label >> count;
  check(in && count > 0 && count < 1000, path + ": bad vocabulary size");
  m.words.resize(count);
  for (std::string& w : m.words) in >> w;
  in >> label >> m.context >> label >> m.width >> label >> heads >> label >> layers;
  check(in && heads > 0 && m.width % heads == 0 && layers > 0 && layers < 100, path + ": bad sizes");

  m.token_table = read_matrix(in, "tok.weight");
  m.position_table = read_matrix(in, "pos.weight");
  for (int i = 0; i < layers; i++) {
    std::string p = "blocks." + std::to_string(i) + ".";
    Block b;
    b.norm1_gain = read_matrix(in, p + "norm1.weight")[0];
    b.norm1_shift = read_matrix(in, p + "norm1.bias")[0];
    b.attention.heads = heads;
    b.attention.qkv = read_matrix(in, p + "qkv.weight");
    b.attention.qkv_bias = read_matrix(in, p + "qkv.bias")[0];
    b.attention.proj = read_matrix(in, p + "proj.weight");
    b.attention.proj_bias = read_matrix(in, p + "proj.bias")[0];
    b.norm2_gain = read_matrix(in, p + "norm2.weight")[0];
    b.norm2_shift = read_matrix(in, p + "norm2.bias")[0];
    b.ffn.up = read_matrix(in, p + "up.weight");
    b.ffn.up_bias = read_matrix(in, p + "up.bias")[0];
    b.ffn.down = read_matrix(in, p + "down.weight");
    b.ffn.down_bias = read_matrix(in, p + "down.bias")[0];
    m.blocks.push_back(b);
  }
  m.norm_gain = read_matrix(in, "norm.weight")[0];
  m.norm_shift = read_matrix(in, "norm.bias")[0];
  return m;
}

}  // namespace tnpu
