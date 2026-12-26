// bpe.h - GPT-2's tokenizer: byte pair encoding.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tnpu {

class BpeTokenizer {
 public:
  // The list of merges, one per line, the most important one first. This file is the whole
  // tokenizer: tokens 0 to 255 are the single bytes, and line n creates token 256 + n.
  explicit BpeTokenizer(const std::string& merges_path);

  std::vector<int> encode(const std::string& text) const;
  std::string decode(const std::vector<int>& ids) const;

  int size() const { return static_cast<int>(tokens_.size()); }
  // The bytes of one token. The last one, <|endoftext|>, separates documents.
  const std::string& token(int id) const { return tokens_.at(static_cast<size_t>(id)); }
  int end_of_text() const { return size() - 1; }

  // One word: starts with single bytes and applies merges until none fits. If `log` is not null,
  // it receives the state after every step.
  std::vector<int> encode_word(const std::string& word, std::vector<std::vector<int>>* log = nullptr) const;

 private:
  std::vector<std::string> tokens_;           // id -> bytes
  int byte_token_[256] = {0};                 // byte -> id
  std::map<std::pair<int, int>, int> merges_;  // two neighbours -> the token that replaces them
};

// Cuts a text into words, before BPE sees it. A space belongs to the word behind it. Letters,
// digits and other characters never share a word.
std::vector<std::string> split_words(const std::string& text);

}  // namespace tnpu
