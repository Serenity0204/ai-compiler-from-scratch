// The scratchpad of chapter 26 against an array in C++, for several numbers of banks.
#include <random>

#include "Vspm.h"
#include "Vspm_2_banks.h"
#include "Vspm_8_banks.h"
#include "Vspm_no_turns.h"
#include "ch26_spm/spm_driver.h"
#include "mini_test.h"

using namespace tnpu;

static const int kPorts = 7, kBytes = 32 * 1024;

// `area`: how many bytes are used. A small area means many collisions. `idle`: 0 = all ports ask all the time.
template <class Spm>
static void random_requests(unsigned seed, int area, int idle, int max_wait) {
  std::mt19937 rng(seed);
  SpmDriver<Spm> d(kPorts, kBytes);
  std::vector<uint8_t> memory(kBytes, 0);
  int top = kBytes - area;  // also test the last bytes of the memory
  for (int a = top; a < kBytes; a += 16) d.add(0, {true, a, 16, std::vector<uint8_t>(16, 0)});
  d.finish();
  std::vector<std::vector<std::vector<uint8_t>>> expected(kPorts);
  for (int t = 0; t < 20000; t++) {
    std::vector<SpmRequest> asking(kPorts);
    for (size_t p = 0; p < kPorts; p++) {
      SpmUser& u = d.users[p];
      // No new requests near the end, so that all of them are served inside this loop.
      if (t < 19900 && u.todo.empty() && (idle == 0 || rng() % static_cast<unsigned>(idle) == 0)) {
        SpmRequest r;
        r.write = rng() % 2 == 0;
        r.bytes = 1 + static_cast<int>(rng() % 16);
        r.address = top + static_cast<int>(rng() % static_cast<unsigned>(area - r.bytes + 1));
        for (int i = 0; r.write && i < r.bytes; i++) r.data.push_back(static_cast<uint8_t>(rng()));
        d.add(static_cast<int>(p), r);
      }
      if (!u.todo.empty()) asking[p] = u.todo.front();
    }
    std::vector<bool> served = d.cycle();
    // Two requests in the same cycle never touch the same bytes, so the order does not matter.
    for (size_t p = 0; p < kPorts; p++) {
      const SpmRequest& r = asking[p];
      if (served[p] && !r.write) expected[p].emplace_back(memory.begin() + r.address, memory.begin() + r.address + r.bytes);
    }
    for (size_t p = 0; p < kPorts; p++) {
      const SpmRequest& r = asking[p];
      if (served[p] && r.write) std::copy(r.data.begin(), r.data.end(), memory.begin() + r.address);
    }
  }
  for (size_t p = 0; p < kPorts; p++) {
    expect(d.users[p].todo.empty() && !d.users[p].read.empty(), "all requests are served");
    expect(expected[p] == d.users[p].read, "port " + std::to_string(p) + " reads what was written");
    expect(d.users[p].longest_wait <= max_wait, "port " + std::to_string(p) + " waited " + std::to_string(d.users[p].longest_wait));
  }
}

static void test_no_collision() {
  // Four users, one bank each: everybody is served in every cycle.
  SpmDriver<Vspm> d(kPorts, kBytes);
  for (int p = 0; p < 4; p++) {
    for (int i = 0; i < 100; i++) d.add(p, {false, (i + p) * 16, 16, {}});
  }
  expect(d.finish() == 101, "100 requests per user in 100 cycles, and one more for the last answer");
}

static void test_lockstep() {
  // Streams that begin in the same bank collide at the beginning and never again.
  SpmDriver<Vspm> d(kPorts, kBytes);
  for (int p = 0; p < 4; p++) {
    for (int i = 0; i < 100; i++) d.add(p, {false, p * 4096 + i * 16, 16, {}});
  }
  expect(d.finish() <= 107, "four streams run side by side");
}

int main() {
  return run_tests({
      {"4 banks, many collisions", [] { random_requests<Vspm>(1, 128, 0, kPorts - 1); }},
      {"4 banks, some collisions", [] { random_requests<Vspm>(2, 4096, 3, kPorts - 1); }},
      {"4 banks, the whole memory", [] { random_requests<Vspm>(3, kBytes, 2, kPorts - 1); }},
      {"2 banks", [] { random_requests<Vspm_2_banks>(4, 256, 0, kPorts - 1); }},
      {"8 banks", [] { random_requests<Vspm_8_banks>(5, 256, 0, kPorts - 1); }},
      {"without taking turns: correct, but unfair", [] { random_requests<Vspm_no_turns>(6, 256, 2, 1000000); }},
      {"no collision, no waiting", test_no_collision},
      {"streams fall into step", test_lockstep},
  });
}
