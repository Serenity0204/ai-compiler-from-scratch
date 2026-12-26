// lookup.h - The task of this chapter's demo model: a dictionary written as a sequence.
//
//   A3  D7  B?  B1  D?     "A is 3, D is 7, what is B? B is 1, what is D?"
//
// Used by the demo and the tests. train.py generates the same kind of sequences.
#pragma once

#include <map>
#include <random>
#include <string>
#include <vector>

#include "ch01_graph/tensor.h"

namespace tnpu {

const int kLookupTokens = 32;    // length of a sequence
const int kLookupFeatures = 21;  // one-hot letter (10), one-hot digit (10), "is a question"
const int kLookupClasses = 11;   // digit 0..9, or 10 = "not known yet"

struct LookupSequence {
  std::vector<std::string> tokens;  // "A3" or "A?"
  std::vector<int> answers;         // per token: the right class, or -1 if it is no question
  Tensor input;                     // [1, tokens, features]
};

// Turns tokens into the model's input and works out the right answers with a std::map.
inline LookupSequence encode_lookup(const std::vector<std::string>& tokens) {
  check(static_cast<int>(tokens.size()) <= kLookupTokens, "the sequence is too long");
  LookupSequence s;
  s.tokens = tokens;
  s.input = make_tensor(DType::F32, {1, kLookupTokens, kLookupFeatures});  // unused tokens stay 0
  std::map<char, int> known;
  for (size_t t = 0; t < tokens.size(); t++) {
    float* x = &s.input.f32[t * kLookupFeatures];
    char letter = tokens[t][0], what = tokens[t][1];
    x[letter - 'A'] = 1;
    if (what == '?') {
      x[20] = 1;
      s.answers.push_back(known.count(letter) > 0 ? known[letter] : 10);
    } else {
      x[10 + what - '0'] = 1;
      known[letter] = what - '0';
      s.answers.push_back(-1);
    }
  }
  return s;
}

inline LookupSequence random_lookup(std::mt19937& rng) {
  std::vector<std::string> tokens;
  std::map<char, bool> known;
  for (int t = 0; t < kLookupTokens; t++) {
    char letter = static_cast<char>('A' + rng() % 10);
    bool ask = known[letter] || rng() % 10 < 6;  // a letter is defined at most once
    char what = ask ? '?' : static_cast<char>('0' + rng() % 10);
    if (!ask) known[letter] = true;
    tokens.push_back({letter, what});
  }
  return encode_lookup(tokens);
}

// The model's answer for token t: the class with the highest score.
inline int lookup_answer(const Tensor& output, int t) {
  int best = 0;
  for (int c = 1; c < kLookupClasses; c++) {
    if (output.f32[t * kLookupClasses + c] > output.f32[t * kLookupClasses + best]) best = c;
  }
  return best;
}

}  // namespace tnpu
