// Chapter 21: the tokenizer, and the faster stages of the compiler.
#include <random>

#include "mini_test.h"
#include "ch10_codegen/dependencies.h"
#include "ch21_gpt2/bpe.h"

using namespace tnpu;

static void test_words() {
  using Words = std::vector<std::string>;
  expect(split_words("Hello, world!") == Words{"Hello", ",", " world", "!"}, "punctuation");
  expect(split_words("it's 12abc") == Words{"it", "'s", " 12", "abc"}, "endings and digits");
  expect(split_words("a   b\n\nc  ") == Words{"a", "  ", " b", "\n", "\n", "c", "  "}, "spaces");
  expect(split_words("").empty(), "empty text");
}

// The expected numbers come from Hugging Face's `tokenizers` library.
static void test_same_as_public_tokenizer() {
  BpeTokenizer bpe("models/gpt2_merges.txt");
  expect(bpe.size() == 50257 && bpe.token(50256) == "<|endoftext|>", "vocabulary");
  struct Case {
    std::string text;
    std::vector<int> ids;
  };
  const std::vector<Case> cases = {
      {"Hello, world!", {15496, 11, 995, 0}},
      {" lowest", {9016}},
      {"It's 2024, isn't it?", {1026, 338, 48609, 11, 2125, 470, 340, 30}},
      {"  two  spaces\n\nand\tlines ", {220, 734, 220, 9029, 198, 198, 392, 197, 6615, 220}},
      {"na\303\257ve caf\303\251 \342\200\224 \342\202\2545\302\275", {2616, 38776, 40304, 851, 10432, 20, 23141}},
      {"\344\273\212\345\244\251\345\244\251\346\260\224\345\276\210\345\245\275\357\274\214", {20015, 232, 25465, 25465, 36365, 242, 36181, 230, 25001, 121, 171, 120, 234}},
      {"\360\237\230\200 ok", {47249, 222, 12876}},
      {"for (int i = 0; i < 10; i++) {}", {1640, 357, 600, 1312, 796, 657, 26, 1312, 1279, 838, 26, 1312, 29577, 23884}},
  };
  for (const Case& c : cases) {
    expect(bpe.encode(c.text) == c.ids, "ids of '" + c.text + "'");
    expect(bpe.decode(c.ids) == c.text, "back to '" + c.text + "'");
  }
}

static void test_any_bytes() {
  BpeTokenizer bpe("models/gpt2_merges.txt");
  std::mt19937 rng(0);
  for (int i = 0; i < 200; i++) {
    std::string text;
    for (int k = 0; k < 30; k++) text += static_cast<char>(rng() % 256);
    expect(bpe.decode(bpe.encode(text)) == text, "nothing may get lost, even in broken UTF-8");
  }
}

// before[j][i]: instruction j has to wait for i, directly or through others.
static std::vector<std::vector<bool>> closure(const std::vector<std::vector<int>>& deps) {
  std::vector<std::vector<bool>> before(deps.size(), std::vector<bool>(deps.size(), false));
  for (size_t j = 0; j < deps.size(); j++) {
    for (int i : deps[j]) {
      before[j][static_cast<size_t>(i)] = true;
      for (size_t k = 0; k < j; k++) before[j][k] = before[j][k] || before[static_cast<size_t>(i)][k];
    }
  }
  return before;
}

static void test_nearest_dependencies() {
  for (unsigned seed = 0; seed < 50; seed++) {
    std::mt19937 rng(seed);
    std::vector<Instr> program;
    for (int i = 0; i < 80; i++) {
      Instr in;
      in.op = static_cast<Opcode>(rng() % 5);
      in.src = static_cast<int32_t>(rng() % 5000);
      in.src2 = static_cast<int32_t>(rng() % 5000);
      in.dst = static_cast<int32_t>(rng() % 5000);
      in.params = static_cast<int32_t>(rng() % 5000);
      in.dram = static_cast<int32_t>(rng() % 300000);
      in.rows = 1 + static_cast<int32_t>(rng() % 4);
      in.row_bytes = 1 + static_cast<int32_t>(rng() % 500);
      in.dram_stride = in.row_bytes + static_cast<int32_t>(rng() % 60000);
      in.in_h = in.in_w = in.out_h = in.out_w = 1;
      in.in_c = in.out_c = 1 + static_cast<int32_t>(rng() % 60);
      program.push_back(in);
    }
    std::vector<std::vector<int>> all = build_dependencies(program), nearest = nearest_dependencies(program);
    expect(closure(all) == closure(nearest), "both must imply the same order");
    size_t a = 0, b = 0;
    for (size_t i = 0; i < program.size(); i++) a += all[i].size(), b += nearest[i].size();
    expect(b < a, "nearest_dependencies must leave something out");
  }
}

int main() {
  return run_tests({{"words", test_words},
                    {"same tokens as the public implementation", test_same_as_public_tokenizer},
                    {"any bytes survive", test_any_bytes},
                    {"nearest dependencies imply all others", test_nearest_dependencies}});
}
