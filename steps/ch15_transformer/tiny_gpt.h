// tiny_gpt.h - A complete GPT in plain C++: vectors, loops, float. No compiler, no chip.
//
// It has the same architecture as GPT-2, but only 1,984 parameters. Its purpose is to be read:
// every part of a Transformer is one small function here.
#pragma once

#include <random>
#include <string>
#include <vector>

namespace tnpu {

using Vector = std::vector<float>;   // the features of one token
using Matrix = std::vector<Vector>;  // one row per token, or a table of weights

// ---- the parts ----

// Multiplies matching numbers and adds everything up.
float dot(const Vector& a, const Vector& b);
Vector add(const Vector& a, const Vector& b);

// Fully connected layer: output i = dot(weight[i], x) + bias[i].
Vector linear(const Vector& x, const Matrix& weight, const Vector& bias);

// Moves the numbers to average 0 and spread 1, then applies a learned gain and shift.
Vector layer_norm(const Vector& x, const Vector& gain, const Vector& shift);

// Like Relu, but with a smooth corner.
float gelu(float x);

// linear -> gelu -> linear, for one token.
struct FeedForward {
  Matrix up, down;
  Vector up_bias, down_bias;
};
Vector feed_forward(const Vector& x, const FeedForward& w);

// The only part where tokens exchange information. Implemented and explained in chapter 16.
struct Attention {
  int heads = 1;
  Matrix qkv, proj;
  Vector qkv_bias, proj_bias;
};
// If `looks_at` is given, it receives one table per head: how much token t looks at token s.
Matrix multi_head_attention(const Matrix& x, const Attention& w, std::vector<Matrix>* looks_at = nullptr);

// Turns scores into probabilities. A low temperature favours the best score even more.
Vector softmax(const Vector& scores, float temperature = 1.0f);

// ---- the model ----

struct Block {
  Vector norm1_gain, norm1_shift, norm2_gain, norm2_shift;
  Attention attention;
  FeedForward ffn;
};
Matrix run_block(const Matrix& x, const Block& b, std::vector<Matrix>* looks_at = nullptr);

struct TinyGpt {
  std::vector<std::string> words;  // the vocabulary: the id of a word is its position here
  int context = 0, width = 0;
  Matrix token_table;              // one row per word
  Matrix position_table;           // one row per position
  std::vector<Block> blocks;
  Vector norm_gain, norm_shift;

  int id_of(const std::string& word) const;
};
TinyGpt load_tiny_gpt(const std::string& path);

// Word ids -> vectors.
Matrix embed(const TinyGpt& m, const std::vector<int>& ids);
// The scores of every word in the vocabulary for being the next one.
Vector next_word_scores(const TinyGpt& m, const std::vector<int>& ids);

// Draws one word at random, following the probabilities. Only the top_k best words take part.
int pick_word(const Vector& scores, float temperature, int top_k, std::mt19937& rng);
// Appends words until the end of the sentence, or until the context is full.
std::vector<int> generate(const TinyGpt& m, std::vector<int> ids, float temperature, int top_k,
                          std::mt19937& rng);

}  // namespace tnpu
