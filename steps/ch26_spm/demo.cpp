// Chapter 26 demo: one memory for three engines.
#include <algorithm>
#include <cstdio>
#include <random>

#include "Vspm.h"
#include "Vspm_2_banks.h"
#include "Vspm_8_banks.h"
#include "Vspm_no_turns.h"
#include "ch26_spm/spm_driver.h"

using namespace tnpu;

static const int kPorts = 7, kBytes = 32 * 1024;

static void where_is_a_byte() {
  std::printf("== 1. Where is a byte? ==\n");
  std::printf("  address   line  bank  row  place\n");
  for (int address : {0, 16, 53, 64, 32767}) {
    std::printf("  %7d %6d %5d %4d %6d\n", address, address / 16, address / 16 % 4, address / 16 / 4, address % 16);
  }
}

static void across_two_banks() {
  std::printf("\n== 2. Sixteen bytes that start in the middle of a line ==\n");
  SpmDriver<Vspm> d(kPorts, kBytes);
  for (int line = 3; line <= 4; line++) {
    SpmRequest w{true, line * 16, 16, {}};
    for (int i = 0; i < 16; i++) w.data.push_back(static_cast<uint8_t>(line * 16 + i));  // every byte holds its own address
    d.add(0, w);
  }
  d.finish();
  d.add(1, {false, 53, 16, {}});
  d.add(1, {false, 53, 4, {}});
  int64_t cycles = d.finish();
  for (const auto& bytes : d.users[1].read) {
    std::printf("  read %2d bytes at 53:", static_cast<int>(bytes.size()));
    for (int b : bytes) std::printf(" %d", b);
    std::printf("\n");
  }
  std::printf("  %d cycles for two requests: one each, and the last answer comes one cycle later\n", static_cast<int>(cycles));
}

static void one_collision() {
  std::printf("\n== 3. Two streams that want the same bank ==\n");
  SpmDriver<Vspm> d(kPorts, kBytes);
  for (int i = 0; i < 6; i++) {
    d.add(0, {false, i * 16, 16, {}});
    d.add(1, {false, 1024 + i * 16, 16, {}});
  }
  Wave w;
  for (int t = 0; t < 7; t++) {
    std::string text[2];
    for (int u = 0; u < 2; u++) {
      const auto& todo = d.users[static_cast<size_t>(u)].todo;
      if (!todo.empty()) text[u] = std::to_string(todo.front().address / 16 % 4);
    }
    std::vector<bool> served = d.cycle();
    for (int u = 0; u < 2; u++) {
      if (!text[u].empty() && !served[static_cast<size_t>(u)]) text[u] += "!";
      w.add(u == 0 ? "A: bank" : "B: bank", text[u]);
    }
  }
  w.print();
  std::printf("  (! = has to wait)\n");
}

template <class Spm>
static void crowd(const char* name) {
  SpmDriver<Spm> d(kPorts, kBytes);
  for (int p = 0; p < kPorts; p++) {
    for (int i = 0; i < 100; i++) d.add(p, {false, 64 * i, 16, {}});  // all of them in bank 0
  }
  d.finish();
  std::printf("  %-22s", name);
  for (const SpmUser& u : d.users) std::printf("%6d", u.longest_wait);
  std::printf("\n");
}

// All engines at work: the MXU reads x and weights and writes results, the VPU reads two inputs and
// writes one output, the DMA moves 8 bytes per cycle. Every stream has its own part of the memory.
template <class Spm>
static void all_engines(int banks) {
  SpmDriver<Spm> d(kPorts, kBytes);
  int requests = 0;
  for (int p = 0; p < kPorts; p++) {
    bool write = p == 2 || p == 5, dma = p == 6;
    for (int i = 0; i < 256; i++) {
      SpmRequest r{write, p * 4096 + i * (dma ? 8 : 16), dma ? 8 : 16, {}};
      if (write) r.data.assign(16, 1);
      d.add(p, r);
      requests++;
    }
  }
  int64_t cycles = d.finish();
  std::printf("  %3d %13d %8d %18.2f\n", banks, requests, static_cast<int>(cycles), static_cast<double>(requests) / static_cast<double>(cycles));
}

static void random_requests() {
  std::printf("\n== 6. Random requests, compared with an array in C++ ==\n");
  SpmDriver<Vspm> d(kPorts, kBytes);
  std::mt19937 rng(1);
  std::vector<uint8_t> memory(kBytes, 0);
  for (int a = 0; a < kBytes; a += 16) d.add(0, {true, a, 16, std::vector<uint8_t>(16, 0)});
  d.finish();
  std::vector<std::vector<std::vector<uint8_t>>> expected(kPorts);
  int count = 0, unaligned = 0;
  for (int t = 0; t < 100000; t++) {
    std::vector<SpmRequest> asking(kPorts);
    for (int p = 0; p < kPorts; p++) {
      SpmUser& u = d.users[static_cast<size_t>(p)];
      if (u.todo.empty() && rng() % 4 != 0) {
        SpmRequest r;
        r.write = rng() % 3 == 0;
        r.bytes = 1 + static_cast<int>(rng() % 16);
        r.address = static_cast<int>(rng() % 512);  // a small area, so that they really meet
        for (int i = 0; r.write && i < r.bytes; i++) r.data.push_back(static_cast<uint8_t>(rng()));
        d.add(p, r);
        count++;
        unaligned += r.address % 16 + r.bytes > 16;
      }
      if (!u.todo.empty()) asking[static_cast<size_t>(p)] = u.todo.front();
    }
    std::vector<bool> served = d.cycle();
    for (size_t p = 0; p < kPorts; p++) {
      const SpmRequest& r = asking[p];
      if (served[p] && !r.write) expected[p].emplace_back(memory.begin() + r.address, memory.begin() + r.address + r.bytes);
    }
    for (size_t p = 0; p < kPorts; p++) {
      const SpmRequest& r = asking[p];
      if (served[p] && r.write) std::copy(r.data.begin(), r.data.end(), memory.begin() + r.address);
    }
  }
  d.finish();
  size_t reads = 0, different = 0;
  int longest = 0;
  for (size_t p = 0; p < kPorts; p++) {
    for (size_t i = 0; i < expected[p].size(); i++, reads++) different += expected[p][i] != d.users[p].read[i];
    longest = std::max(longest, d.users[p].longest_wait);
  }
  std::printf("  %d requests, %d of them across two banks\n", count, unaligned);
  std::printf("  %d answers, %d different; the longest wait was %d cycles\n", static_cast<int>(reads), static_cast<int>(different), longest);
  check(different == 0, "the scratchpad is wrong");
}

int main() {
  where_is_a_byte();
  across_two_banks();
  one_collision();
  std::printf("\n== 4. Everybody wants bank 0: the longest wait of every port ==\n");
  std::printf("  %-22s", "port");
  for (int p = 0; p < kPorts; p++) std::printf("%6d", p);
  std::printf("\n");
  crowd<Vspm_no_turns>("port 0 always first");
  crowd<Vspm>("taking turns");
  std::printf("\n== 5. How many banks? ==\n  banks   requests   cycles   requests per cycle\n");
  all_engines<Vspm_2_banks>(2);
  all_engines<Vspm>(4);
  all_engines<Vspm_8_banks>(8);
  random_requests();
  return 0;
}
