// Chapter 25 demo: one PE, a 2x2 array by hand, then 16x16.
#include <cstdio>
#include <random>
#include <string>

#include "Varray2x2.h"
#include "Vpe.h"
#include "Vsystolic_array.h"
#include "ch25_systolic/array_driver.h"

using namespace tnpu;

static std::string signed8(uint8_t v) { return std::to_string(static_cast<int8_t>(v)); }
static int sum_of(Clocked<Vpe>& pe) { return get_signed(pe->sum_out, 0, 20); }

static void give_weight(Clocked<Vpe>& pe, int weight) {
  pe->w_valid_in = 1;
  pe->w_steps_in = 0;  // it has arrived
  pe->w_in = static_cast<uint8_t>(weight);
  pe.tick();
  pe->w_valid_in = 0;
}

static void show_pe() {
  std::printf("== 1. One processing element ==\n");
  Clocked<Vpe> pe;
  pe.reset();
  give_weight(pe, 5);
  Wave wave;
  const int xs[] = {1, 3, -2, 0}, sums[] = {0, 10, 100, 0};
  for (int t = 0; t < 4; t++) {
    pe->x_in = static_cast<uint8_t>(xs[t]);
    pe->take_in = t == 0;  // start to use the waiting weight
    pe->sum_in = static_cast<uint32_t>(sums[t]);
    pe.settle();
    wave.add("x_in", xs[t]);
    wave.add("sum_in", sums[t]);
    wave.add("x_out", t == 0 ? "" : signed8(pe->x_out));
    wave.add("sum_out", t == 0 ? "" : std::to_string(sum_of(pe)));
    pe.tick();
  }
  std::printf("  weight 5: sum_out = sum_in + x_in * 5, one cycle later\n");
  wave.print();
}

static const Batch kSmall = {{{5, 7}, {6, 8}}, {{1, 2}, {3, 4}}};

// Four PEs, connected by hand, to see every number that moves.
static void show_four_pes() {
  std::printf("\n== 2. Four of them, connected by hand ==\n");
  std::printf("  weights 5 7   vectors [1, 2] and [3, 4]\n          6 8\n");
  Clocked<Vpe> pe[2][2];
  for (int r = 0; r < 2; r++) {
    for (int c = 0; c < 2; c++) {
      pe[r][c].reset();
      give_weight(pe[r][c], kSmall.weights[static_cast<size_t>(r)][static_cast<size_t>(c)]);
    }
  }
  // Row 1 gets its numbers one cycle after row 0.
  const int edge[2][5] = {{1, 3, 0, 0, 0}, {0, 2, 4, 0, 0}};
  Wave wave;
  for (int t = 0; t < 5; t++) {
    for (int r = 0; r < 2; r++) {
      for (int c = 0; c < 2; c++) {
        // The wires: x from the left neighbor, the sum from the one above.
        pe[r][c]->x_in = c == 0 ? static_cast<uint8_t>(edge[r][t]) : pe[r][0]->x_out;
        pe[r][c]->sum_in = r == 0 ? 0 : pe[0][c]->sum_out;
        pe[r][c]->take_in = t == r + c;
      }
    }
    for (int r = 0; r < 2; r++) {
      for (int c = 0; c < 2; c++) {
        bool useful = t >= r + c && t < r + c + 2;
        std::string name = "x in " + std::to_string(r) + "," + std::to_string(c);
        wave.add(name, useful ? signed8(pe[r][c]->x_in) : "");
      }
    }
    for (int c = 0; c < 2; c++) {
      bool useful = t >= 2 + c && t < 4 + c;
      wave.add("out " + std::to_string(c), useful ? std::to_string(sum_of(pe[1][c])) : "");
    }
    for (auto& row : pe) {
      for (auto& p : row) p.tick();
    }
  }
  wave.print();
}

static void show_small_array() {
  std::printf("\n== 3. The same with systolic_array.sv, 2x2 ==\n");
  Clocked<Varray2x2> array;
  ArrayResult r = run_array(array, 2, 2, 20, {kSmall}, [](int64_t) { return false; });
  for (size_t i = 0; i < r.out.size(); i++) {
    std::printf("  [%d, %d] -> [%d, %d]\n", kSmall.vectors[i][0], kSmall.vectors[i][1], r.out[i][0], r.out[i][1]);
  }
  std::printf("  %lld cycles: 2 for the weights, 2 vectors, 3 through the array\n", static_cast<long long>(r.cycles));
}

static std::vector<Batch> random_batches(int count, int vectors, std::mt19937& rng) {
  std::uniform_int_distribution<int> value(-128, 127);
  std::vector<Batch> out(static_cast<size_t>(count));
  for (Batch& b : out) {
    b.weights.assign(16, Row(16));
    b.vectors.assign(static_cast<size_t>(vectors), Row(16));
    for (Row& row : b.weights) for (int32_t& v : row) v = value(rng);
    for (Row& row : b.vectors) for (int32_t& v : row) v = value(rng);
  }
  return out;
}

static void show_big_array() {
  std::printf("\n== 4. 16x16: how often do the weights change? ==\n");
  std::printf("  vectors per     cycles   vectors went in   multiplications\n");
  std::printf("  set of weights           during            per cycle\n");
  std::mt19937 rng(25);
  Clocked<Vsystolic_array> array;
  int compared = 0, different = 0;
  for (int vectors : {1, 4, 16, 64, 196}) {
    std::vector<Batch> batches = random_batches(20, vectors, rng);
    ArrayResult r = run_array(array, 16, 16, 20, batches, [](int64_t) { return false; });
    size_t at = 0;
    for (const Batch& b : batches) {
      for (const Row& row : multiply(b)) {
        compared += 16;
        different += row != r.out[at++];
      }
    }
    std::printf("  %7d       %7lld       %5.1f%%             %5.1f\n", vectors, static_cast<long long>(r.cycles),
                100.0 * r.busy / r.cycles, 256.0 * r.busy / r.cycles);
  }
  std::printf("  compared with a loop in C++: %d sums, %d different\n", compared, different);
  if (different != 0) std::exit(1);
}

static void show_width() {
  std::printf("\n== 5. How many bits does a sum need? ==\n");
  Batch worst;
  worst.weights.assign(16, Row(16, -128));
  worst.vectors.assign(1, Row(16, -128));
  Clocked<Vsystolic_array> array;
  ArrayResult r = run_array(array, 16, 16, 20, {worst}, [](int64_t) { return false; });
  std::printf("  16 x (-128) x (-128) = %d, a 20-bit register holds up to %d\n", r.out[0][0], (1 << 19) - 1);
}

int main() {
  show_pe();
  show_four_pes();
  show_small_array();
  show_big_array();
  show_width();
}
