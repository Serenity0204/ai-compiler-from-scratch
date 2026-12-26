// Chapter 25: the systolic array against a plain matrix product.
#include <random>

#include "Varray2x2.h"
#include "Varray3x5.h"
#include "Varray4x4.h"
#include "Vsystolic_array.h"
#include "ch25_systolic/array_driver.h"
#include "mini_test.h"

using namespace tnpu;

static std::mt19937 rng(2);
static int between(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static std::vector<Batch> random_batches(int rows, int cols, int count, int most_vectors) {
  std::vector<Batch> out(static_cast<size_t>(count));
  for (Batch& b : out) {
    bool extreme = between(0, 4) == 0;  // only -128 and 127: the largest sums
    auto value = [&] { return extreme ? (between(0, 1) ? 127 : -128) : between(-128, 127); };
    b.weights.assign(static_cast<size_t>(rows), Row(static_cast<size_t>(cols)));
    b.vectors.assign(static_cast<size_t>(between(1, most_vectors)), Row(static_cast<size_t>(rows)));
    for (Row& row : b.weights) for (int32_t& v : row) v = value();
    for (Row& row : b.vectors) for (int32_t& v : row) v = value();
  }
  return out;
}

template <class Array>
static void compare(int rows, int cols, int rounds) {
  Clocked<Array> array;
  for (int round = 0; round < rounds; round++) {
    std::vector<Batch> batches = random_batches(rows, cols, between(1, 12), round % 2 ? 3 : 40);
    int busy = between(0, 3);  // how often the memory has no vector for us
    ArrayResult r = run_array(array, rows, cols, 20, batches, [&](int64_t) { return between(0, 3) < busy; });
    std::vector<Row> expected;
    for (const Batch& b : batches) for (const Row& row : multiply(b)) expected.push_back(row);
    expect(r.out == expected, "same sums as C++");
  }
}

// If a set of weights is used for at least 16 vectors, changing the weights costs nothing.
static void test_no_gaps() {
  Clocked<Vsystolic_array> array;
  std::vector<Batch> batches = random_batches(16, 16, 10, 1);
  for (Batch& b : batches) b.vectors.assign(16, b.vectors[0]);
  ArrayResult r = run_array(array, 16, 16, 20, batches, [](int64_t) { return false; });
  expect(r.cycles == 16 + 10 * 16 + 31, "16 cycles for the first weights, 160 vectors, 31 cycles through the array");
}

int main() {
  return run_tests({
      {"2x2 against C++", [] { compare<Varray2x2>(2, 2, 200); }},
      {"4x4 against C++", [] { compare<Varray4x4>(4, 4, 200); }},
      {"3x5 against C++: rows and columns are not mixed up", [] { compare<Varray3x5>(3, 5, 200); }},
      {"16x16 against C++", [] { compare<Vsystolic_array>(16, 16, 60); }},
      {"weights change without a gap", test_no_gaps},
  });
}
