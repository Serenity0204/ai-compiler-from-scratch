// parallel.h - Uses all CPU cores for large jobs. Added in chapter 21, for GPT-2: simulating one
// token needs 163 million multiplications. The results do not depend on the number of threads.
#pragma once

#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

namespace tnpu {

// Calls body(begin, end) on pieces of [0, count) that cover it completely. `work` is the total
// number of multiplications: starting threads for a small job would take longer than the job.
template <typename Body>
void parallel_for(int count, int64_t work, const Body& body) {
  int cores = static_cast<int>(std::thread::hardware_concurrency());
  int threads = std::min({cores, count, static_cast<int>(work / 1000000)});
  if (threads <= 1) return body(0, count);
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; t++) {
    pool.emplace_back([&body, count, threads, t] { body(int64_t{count} * t / threads, int64_t{count} * (t + 1) / threads); });
  }
  body(0, count / threads);
  for (std::thread& t : pool) t.join();
}

// Sum of a[i] * b[i]. Eight running sums instead of one let the C++ compiler use SIMD
// instructions: it must not change the order of float additions by itself.
inline float fast_dot(const float* a, const float* b, int n) {
  float sum[8] = {0};
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    for (int k = 0; k < 8; k++) sum[k] += a[i + k] * b[i + k];
  }
  float total = 0;
  for (; i < n; i++) total += a[i] * b[i];
  for (float s : sum) total += s;
  return total;
}

}  // namespace tnpu
