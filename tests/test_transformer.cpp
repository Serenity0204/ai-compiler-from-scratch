// Chapters 15 and 16: the parts of a Transformer, against numbers worked out by hand and PyTorch.
#include <cmath>
#include <fstream>
#include <sstream>

#include "mini_test.h"
#include "ch16_attention/attention.h"

using namespace tnpu;

static void expect_near(const Vector& a, const Vector& b, float tolerance, const std::string& what) {
  expect(a.size() == b.size(), what + ": size");
  for (size_t i = 0; i < a.size(); i++) {
    expect(std::fabs(a[i] - b[i]) <= tolerance, what + ": " + std::to_string(a[i]) + " instead of " + std::to_string(b[i]));
  }
}

static void test_parts() {
  Vector one(4, 1.0f), zero(4, 0.0f);
  expect_near(layer_norm({1, 1, 3, 3}, one, zero), {-1, -1, 1, 1}, 1e-4f, "layer norm");
  expect_near(layer_norm({1, 1, 3, 3}, {2, 2, 2, 2}, one), {-1, -1, 3, 3}, 1e-4f, "gain and shift");
  expect_near({gelu(-1), gelu(0), gelu(1), gelu(2)}, {-0.1587f, 0, 0.8413f, 1.9545f}, 1e-3f, "gelu");
  expect_near(softmax({2, 1, 0}), {0.665f, 0.245f, 0.090f}, 1e-3f, "softmax");
  expect_near(softmax({2, 1, 0}, 0.5f), {0.867f, 0.117f, 0.016f}, 1e-3f, "low temperature");
  expect_near(linear({1, 2}, {{1, 0}, {3, 1}}, {0, 10}), {1, 15}, 0, "linear");
}

static void test_attention_by_hand() {
  Matrix q = {{2, 0}, {0, 2}, {0, 2}}, k = {{2, 0}, {0, 2}, {-2, 0}}, v = {{3, 0}, {7, 0}, {0, 1}};
  AttentionSteps a = attention(q, k, v, true);
  expect_near(a.weights[0], {1, 0, 0}, 0, "the first token only sees itself");
  expect_near(a.weights[2], {0.053f, 0.894f, 0.053f}, 1e-3f, "D? looks at D7");
  expect_near(a.output[2], {6.42f, 0.053f}, 0.01f, "the answer is close to 7");
  AttentionSteps all = attention(q, k, v, false);
  expect(all.scores[0].size() == 3 && all.weights[0][2] > 0, "without the mask everything is visible");
}

static void test_the_future_is_invisible() {
  TinyGpt m = load_tiny_gpt("models/tiny_gpt.txt");
  Matrix a = embed(m, {0, 7, 14}), b = embed(m, {0, 7, 3});  // only the last word differs
  Matrix ya = run_block(a, m.blocks[0]), yb = run_block(b, m.blocks[0]);
  expect(ya[0] == yb[0] && ya[1] == yb[1] && ya[2] != yb[2], "earlier tokens do not notice");
}

static void test_same_as_pytorch() {
  TinyGpt m = load_tiny_gpt("models/tiny_gpt.txt");
  std::ifstream in("models/tiny_gpt.txt");
  std::string line;
  int cases = 0;
  while (std::getline(in, line)) {
    if (line.rfind("expect ", 0) != 0) continue;
    std::istringstream s(line.substr(7));
    int count = 0;
    s >> count;
    std::vector<int> ids(count);
    std::string word;
    for (int& id : ids) {
      s >> word;
      id = m.id_of(word);
    }
    Vector expected(m.words.size());
    for (float& v : expected) s >> v;
    expect_near(next_word_scores(m, ids), expected, 1e-3f, "scores");
    cases++;
  }
  expect(cases == 3, "three reference sentences");
}

static void test_generate() {
  TinyGpt m = load_tiny_gpt("models/tiny_gpt.txt");
  std::mt19937 rng(0);
  std::string text;
  for (int id : generate(m, {m.id_of("明天"), m.id_of("下雨")}, 0, 1, rng)) text += m.words[id];
  expect(text == "明天下雨，天气很冷，我想喝热汤。", text);
  int counts[3] = {0, 0, 0};
  for (int i = 0; i < 6000; i++) counts[pick_word({2, 1, 0}, 1.0f, 2, rng)]++;
  expect(counts[2] == 0, "top-k leaves out the third word");
  expect(std::abs(counts[0] / 6000.0 - 0.731) < 0.03, "drawn according to the probabilities");
  expect_error([&] { m.id_of("雪"); }, "not in the vocabulary");
  expect_error([&] { embed(m, std::vector<int>(13, 0)); }, "too long");
}

int main() {
  return run_tests({{"the parts", test_parts},
                    {"attention by hand", test_attention_by_hand},
                    {"the future is invisible", test_the_future_is_invisible},
                    {"same scores as PyTorch", test_same_as_pytorch},
                    {"writing sentences", test_generate}});
}
