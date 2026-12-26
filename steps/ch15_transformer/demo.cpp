// Chapter 15 demo: every part of a Transformer, with numbers small enough to check by hand,
// and a tiny GPT that finishes sentences about the weather.
#include <algorithm>
#include <cstdio>

#include "ch15_transformer/tiny_gpt.h"

using namespace tnpu;

// Prints text padded to a width in terminal columns. A Chinese character takes 2 columns.
static void print_padded(const std::string& s, int width) {
  int columns = 0;
  for (unsigned char c : s) {
    if (c < 0x80) columns += 1;        // ASCII
    else if (c >= 0xC0) columns += 2;  // first byte of a longer character
  }
  std::printf("%s%*s", s.c_str(), std::max(width - columns, 0), "");
}

static void print_vector(const char* label, const Vector& v) {
  std::printf("  %-22s[", label);
  for (float x : v) std::printf(" %5.2f", x);
  std::printf(" ]\n");
}

static void parts_by_hand() {
  std::printf("== 1. The parts, one by one ==\n");
  std::printf("embedding + position\n");
  print_vector("meaning", {0.5f, 2.0f});
  print_vector("position", {0.1f, -0.2f});
  print_vector("sum", add({0.5f, 2.0f}, {0.1f, -0.2f}));

  std::printf("residual connection\n");
  print_vector("before the layer", {1.0f, 5.0f});
  print_vector("what the layer adds", {0.2f, -1.0f});
  print_vector("after the layer", add({1.0f, 5.0f}, {0.2f, -1.0f}));

  std::printf("LayerNorm\n");
  Vector one = {1, 1, 1, 1}, zero = {0, 0, 0, 0};
  print_vector("[1 1 3 3]", layer_norm({1, 1, 3, 3}, one, zero));
  print_vector("[100 100 300 300]", layer_norm({100, 100, 300, 300}, one, zero));

  std::printf("GELU next to Relu\n");
  Vector xs = {-3, -2, -1, 0, 1, 2, 3}, relu, smooth;
  for (float x : xs) {
    relu.push_back(std::max(x, 0.0f));
    smooth.push_back(gelu(x));
  }
  print_vector("x", xs);
  print_vector("relu(x)", relu);
  print_vector("gelu(x)", smooth);

  std::printf("feed-forward network\n");
  FeedForward f;
  f.up = {{1, 0}, {0, 1}, {1, -1}};
  f.up_bias = {0, 0, 0};
  f.down = {{1, 1, 0}, {0, 1, 1}};
  f.down_bias = {0, 0};
  Vector wide = linear({1, 2}, f.up, f.up_bias);
  print_vector("[1 2] made wider", wide);
  for (float& v : wide) v = gelu(v);
  print_vector("after gelu", wide);
  print_vector("back to 2 numbers", feed_forward({1, 2}, f));

  std::printf("softmax of the scores [2 1 0]\n");
  print_vector("temperature 0.5", softmax({2, 1, 0}, 0.5f));
  print_vector("temperature 1", softmax({2, 1, 0}, 1.0f));
  print_vector("temperature 2", softmax({2, 1, 0}, 2.0f));
}

static std::vector<int> ids_of(const TinyGpt& m, const std::vector<std::string>& text) {
  std::vector<int> ids;
  for (const std::string& w : text) ids.push_back(m.id_of(w));
  return ids;
}

static void one_sentence(const TinyGpt& m) {
  std::printf("\n== 2. One sentence through the tiny GPT ==\n");
  std::vector<std::string> text = {"今天", "下雨", "，", "天气", "很"};
  std::vector<int> ids = ids_of(m, text);
  std::printf("tokens and ids:");
  for (size_t t = 0; t < ids.size(); t++) std::printf("  %s=%d", text[t].c_str(), ids[t]);
  std::printf("\n");

  Matrix x = embed(m, ids);
  std::printf("the last token, 很, on its way through the model: every line is %d numbers\n", m.width);
  print_vector("word vector", m.token_table[ids.back()]);
  print_vector("+ position 4", x.back());
  std::vector<std::vector<Matrix>> looks(m.blocks.size());
  for (size_t b = 0; b < m.blocks.size(); b++) {
    x = run_block(x, m.blocks[b], &looks[b]);
    print_vector(("after block " + std::to_string(b)).c_str(), x.back());
  }
  print_vector("after the last norm", layer_norm(x.back(), m.norm_gain, m.norm_shift));

  Vector scores = next_word_scores(m, ids), p = softmax(scores);
  for (const char* w : {"冷", "好", "热"}) {
    std::printf("  next word %s?          score %6.2f, probability %5.1f%%\n", w, scores[m.id_of(w)], 100 * p[m.id_of(w)]);
  }

  std::printf("where 很 looks:        ");
  for (const std::string& w : text) print_padded(w, 8);
  std::printf("\n");
  for (size_t b = 0; b < looks.size(); b++) {
    for (size_t h = 0; h < looks[b].size(); h++) {
      std::printf("  block %zu, head %zu      ", b, h);
      for (float p : looks[b][h].back()) std::printf("%3.0f%%    ", 100 * p);
      std::printf("\n");
    }
  }
}

static void next_words(const TinyGpt& m) {
  std::printf("\n== 3. The same last word, three different contexts ==\n");
  std::vector<std::vector<std::string>> texts = {{"今天", "天气", "很"},
                                                 {"今天", "下雨", "，", "天气", "很"},
                                                 {"今天", "出太阳", "，", "天气", "很"}};
  for (const auto& text : texts) {
    Vector p = softmax(next_word_scores(m, ids_of(m, text)));
    std::string joined;
    for (const std::string& w : text) joined += w;
    std::printf("  ");
    print_padded(joined + "＿", 24);
    for (const char* w : {"好", "冷", "热"}) std::printf("%s %5.1f%%   ", w, 100 * p[m.id_of(w)]);
    std::printf("\n");
  }
}

static void write_sentences(const TinyGpt& m) {
  std::printf("\n== 4. Writing, one word at a time ==\n");
  std::mt19937 rng(4);
  for (float temperature : {0.0f, 1.0f}) {
    std::printf("temperature %.0f\n", temperature);
    for (int i = 0; i < 4; i++) {
      std::vector<int> ids = generate(m, {m.id_of("今天")}, temperature, 5, rng);
      std::printf("  ");
      for (int id : ids) std::printf("%s", m.words[id].c_str());
      std::printf("\n");
    }
  }
}

static void count_parameters(const char* name, long long vocab, long long context, long long width, long long layers) {
  long long tokens = vocab * width, positions = context * width;
  long long attention = layers * (4 * width * width + 4 * width);
  long long ffn = layers * (8 * width * width + 5 * width);
  long long norms = layers * 4 * width + 2 * width;
  long long total = tokens + positions + attention + ffn + norms;
  std::printf("  %-10s %12lld %10lld %12lld %12lld %8lld %13lld\n", name, tokens, positions, attention, ffn, norms, total);
}

int main() {
  parts_by_hand();
  TinyGpt m = load_tiny_gpt("models/tiny_gpt.txt");
  one_sentence(m);
  next_words(m);
  write_sentences(m);
  std::printf("\n== 5. Where are the parameters? ==\n");
  std::printf("  %-10s %12s %10s %12s %12s %8s %13s\n", "model", "words", "positions", "attention", "FFN", "norms", "total");
  count_parameters("tiny GPT", 16, 12, 8, 2);
  count_parameters("GPT-2", 50257, 1024, 768, 12);
  return 0;
}
