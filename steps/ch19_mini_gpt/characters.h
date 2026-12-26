// characters.h - The simplest tokenizer: every character is one token.
#pragma once

#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "ch01_graph/tensor.h"  // check()

namespace tnpu {

inline std::string read_text_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  check(f.good(), "cannot open " + path);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

class Characters {
 public:
  // The file contains every character once. Its position is its token id.
  explicit Characters(const std::string& path) : all_(read_text_file(path)) {}

  std::vector<int> encode(const std::string& text) const {
    std::vector<int> ids;
    for (char c : text) {
      size_t id = all_.find(c);
      check(id != std::string::npos, std::string("the model does not know the character '") + c + "'");
      ids.push_back(static_cast<int>(id));
    }
    return ids;
  }
  std::string decode(const std::vector<int>& ids) const {
    std::string text;
    for (int id : ids) text += all_.at(static_cast<size_t>(id));
    return text;
  }

 private:
  std::string all_;
};

}  // namespace tnpu
