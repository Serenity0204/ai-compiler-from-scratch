#include "ch21_gpt2/bpe.h"

#include <fstream>

#include "ch01_graph/tensor.h"  // check()

namespace tnpu {

// ---------------------------------------------------------------- UTF-8

// Reads the character that starts at text[at], and moves `at` behind it. Broken input is read as
// single bytes: a tokenizer must accept everything.
static uint32_t next_char(const std::string& text, size_t& at) {
  uint8_t first = static_cast<uint8_t>(text[at++]);
  int more = first >= 0xF0 ? 3 : first >= 0xE0 ? 2 : first >= 0xC0 ? 1 : 0;
  if (at + static_cast<size_t>(more) > text.size()) more = 0;
  uint32_t c = more == 0 ? first : first & (0x3Fu >> more);
  for (int i = 0; i < more; i++) c = c << 6 | (static_cast<uint8_t>(text[at++]) & 0x3Fu);
  return c;
}

// ---------------------------------------------------------------- words

enum class CharKind { Space, Letter, Digit, Other };

// Exact for ASCII. For the rest of Unicode the most common blocks are listed; everything else
// counts as a letter. (The original uses the complete Unicode tables.)
static CharKind kind_of(uint32_t c) {
  struct Range {
    uint32_t first, last;
    CharKind kind;
  };
  static const Range kRanges[] = {
      {0x09, 0x0D, CharKind::Space},      {0x20, 0x20, CharKind::Space},      {0x00, 0x2F, CharKind::Other},
      {'0', '9', CharKind::Digit},        {0x3A, 0x40, CharKind::Other},      {0x5B, 0x60, CharKind::Other},
      {0x7B, 0x84, CharKind::Other},      {0x85, 0x85, CharKind::Space},      {0x86, 0x9F, CharKind::Other},
      {0xA0, 0xA0, CharKind::Space},      {0xAA, 0xAA, CharKind::Letter},     {0xB2, 0xB3, CharKind::Digit},
      {0xB5, 0xB5, CharKind::Letter},     {0xB9, 0xB9, CharKind::Digit},      {0xBA, 0xBA, CharKind::Letter},
      {0xBC, 0xBE, CharKind::Digit},      {0xA1, 0xBF, CharKind::Other},      {0xD7, 0xD7, CharKind::Other},
      {0xF7, 0xF7, CharKind::Other},      {0x300, 0x36F, CharKind::Other},    {0x2000, 0x200A, CharKind::Space},
      {0x2028, 0x2029, CharKind::Space},  {0x202F, 0x202F, CharKind::Space},  {0x205F, 0x205F, CharKind::Space},
      {0x2070, 0x2070, CharKind::Digit},  {0x2074, 0x2079, CharKind::Digit},  {0x2080, 0x2089, CharKind::Digit},
      {0x2150, 0x2189, CharKind::Digit},  {0x2460, 0x249B, CharKind::Digit},  {0x2010, 0x2BFF, CharKind::Other},
      {0x3000, 0x3000, CharKind::Space},  {0x3001, 0x3004, CharKind::Other},  {0x3008, 0x3020, CharKind::Other},
      {0xFE00, 0xFE6F, CharKind::Other},  {0xFF10, 0xFF19, CharKind::Digit},  {0xFF01, 0xFF20, CharKind::Other},
      {0x1F000, 0x1FAFF, CharKind::Other}};
  for (const Range& r : kRanges) {
    if (c >= r.first && c <= r.last) return r.kind;
  }
  return CharKind::Letter;
}

std::vector<std::string> split_words(const std::string& text) {
  std::vector<std::string> words;
  // The end of the run of equal characters that starts at `at`.
  auto run_end = [&](size_t at, CharKind kind) {
    while (at < text.size()) {
      size_t next = at;
      if (kind_of(next_char(text, next)) != kind) break;
      at = next;
    }
    return at;
  };
  for (size_t at = 0; at < text.size();) {
    size_t end = at;
    for (const char* ending : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {  // it's -> it + 's
      std::string e = ending;
      if (end == at && text.compare(at, e.size(), e) == 0) end = at + e.size();
    }
    size_t start = text[at] == ' ' && at + 1 < text.size() ? at + 1 : at;
    size_t peek = start;
    CharKind kind = kind_of(next_char(text, peek));
    if (end == at && kind != CharKind::Space) end = run_end(start, kind);
    if (end == at) {  // several spaces: the last one belongs to the next word
      end = run_end(at, CharKind::Space);
      if (end < text.size()) {
        size_t last = at, next = at;
        while (next < end) {
          last = next;
          next_char(text, next);
        }
        if (last > at) end = last;
      }
    }
    words.push_back(text.substr(at, end - at));
    at = end;
  }
  return words;
}

// ---------------------------------------------------------------- the vocabulary

BpeTokenizer::BpeTokenizer(const std::string& path) {
  // In the file every byte is written as a visible character: printable bytes as themselves, the
  // others (a space, for example) as the characters from U+0100 on. Tokens 0 to 255 have this order.
  std::unordered_map<uint32_t, int> byte_of;  // visible character -> byte
  for (int pass = 0; pass < 2; pass++) {
    uint32_t replacement = 0x100;
    for (int b = 0; b < 256; b++) {
      bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
      if (!printable && pass == 1) byte_of[replacement++] = b;
      if (printable && pass == 0) byte_of[static_cast<uint32_t>(b)] = b;
      if (printable != (pass == 0)) continue;
      byte_token_[b] = size();
      tokens_.push_back(std::string(1, static_cast<char>(b)));
    }
  }
  std::unordered_map<std::string, int> id_of;
  for (int i = 0; i < 256; i++) id_of[tokens_[static_cast<size_t>(i)]] = i;

  std::ifstream f(path);
  check(f.good(), "cannot open " + path);
  std::string line;
  std::getline(f, line);  // the version
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    std::string parts[2];
    int part = 0;
    for (size_t at = 0; at < line.size();) {
      uint32_t c = next_char(line, at);
      if (c == ' ') {
        part = 1;
        continue;
      }
      check(byte_of.count(c) > 0, path + ": bad line: " + line);
      parts[part] += static_cast<char>(byte_of[c]);
    }
    check(id_of.count(parts[0]) > 0 && id_of.count(parts[1]) > 0, path + ": bad line: " + line);
    merges_[{id_of[parts[0]], id_of[parts[1]]}] = size();
    id_of[parts[0] + parts[1]] = size();
    tokens_.push_back(parts[0] + parts[1]);
  }
  tokens_.push_back("<|endoftext|>");
}

std::vector<int> BpeTokenizer::encode_word(const std::string& word, std::vector<std::vector<int>>* log) const {
  std::vector<int> ids;
  for (char c : word) ids.push_back(byte_token_[static_cast<uint8_t>(c)]);
  while (true) {
    if (log != nullptr) log->push_back(ids);
    // The merge with the smallest number was learned first, so it is the most common one.
    int best = -1;
    size_t place = 0;
    for (size_t i = 0; i + 1 < ids.size(); i++) {
      auto it = merges_.find({ids[i], ids[i + 1]});
      if (it != merges_.end() && (best < 0 || it->second < best)) {
        best = it->second;
        place = i;
      }
    }
    if (best < 0) return ids;
    ids[place] = best;
    ids.erase(ids.begin() + static_cast<int64_t>(place) + 1);
  }
}

std::vector<int> BpeTokenizer::encode(const std::string& text) const {
  std::vector<int> all;
  std::unordered_map<std::string, std::vector<int>> known;  // most words appear many times
  for (const std::string& word : split_words(text)) {
    auto it = known.find(word);
    if (it == known.end()) it = known.insert({word, encode_word(word)}).first;
    all.insert(all.end(), it->second.begin(), it->second.end());
  }
  return all;
}

std::string BpeTokenizer::decode(const std::vector<int>& ids) const {
  std::string text;
  for (int id : ids) text += token(id);
  return text;
}

}  // namespace tnpu
