// spm_driver.h - Several users of the scratchpad, each with a list of requests.
#pragma once

#include <deque>
#include <vector>

#include "ch01_graph/tensor.h"  // check()
#include "ch24_rtl_basics/clocked.h"
#include "ch26_spm/bits.h"

namespace tnpu {

struct SpmRequest {
  bool write = false;
  int address = 0;
  int bytes = 16;
  std::vector<uint8_t> data;  // only for writes
};

struct SpmUser {
  std::deque<SpmRequest> todo;              // the first one is asking now
  std::vector<std::vector<uint8_t>> read;   // answers, in order
  std::deque<int> expected;                 // how long the next answers are
  int waiting = 0;                          // cycles the current request has been waiting
  int longest_wait = 0;
};

template <class Spm>
class SpmDriver {
 public:
  SpmDriver(int ports, int bytes) : users(static_cast<size_t>(ports)) {
    while ((1 << address_bits_) < bytes) address_bits_++;
    spm.reset();
  }

  void add(int user, const SpmRequest& r) { users[static_cast<size_t>(user)].todo.push_back(r); }

  // One clock cycle. Returns which users were served.
  std::vector<bool> cycle() {
    for (size_t p = 0; p < users.size(); p++) {
      bool valid = !users[p].todo.empty();
      set_bits(spm->req_valid, static_cast<int>(p), 1, valid);
      if (!valid) continue;
      const SpmRequest& r = users[p].todo.front();
      int port = static_cast<int>(p);
      set_bits(spm->req_write, port, 1, r.write);
      set_bits(spm->req_addr, port * address_bits_, address_bits_, static_cast<uint64_t>(r.address));
      set_bits(spm->req_len, port * 5, 5, static_cast<uint64_t>(r.bytes));
      for (size_t i = 0; i < r.data.size(); i++) set_bits(spm->req_data, port * 128 + static_cast<int>(i) * 8, 8, r.data[i]);
    }
    spm.settle();

    std::vector<bool> served;
    for (size_t p = 0; p < users.size(); p++) {
      SpmUser& u = users[p];
      int port = static_cast<int>(p);
      // The answer to the request of the cycle before.
      if (get_bits(spm->rsp_valid, port, 1)) {
        check(!u.expected.empty(), "the scratchpad answered, but nobody asked");
        std::vector<uint8_t> bytes;
        for (int i = 0; i < 16; i++) bytes.push_back(static_cast<uint8_t>(get_bits(spm->rsp_data, port * 128 + i * 8, 8)));
        for (int i = u.expected.front(); i < 16; i++) check(bytes[static_cast<size_t>(i)] == 0, "bytes after the end must be 0");
        bytes.resize(static_cast<size_t>(u.expected.front()));
        u.expected.pop_front();
        u.read.push_back(bytes);
      }
      bool ok = !u.todo.empty() && get_bits(spm->req_ready, port, 1);
      served.push_back(ok);
      if (ok) {
        if (!u.todo.front().write) u.expected.push_back(u.todo.front().bytes);
        u.todo.pop_front();
        u.waiting = 0;
      } else if (!u.todo.empty()) {
        u.waiting++;
        u.longest_wait = u.waiting > u.longest_wait ? u.waiting : u.longest_wait;
      }
    }
    spm.tick();
    return served;
  }

  // Runs until all requests are served and all answers are there. Returns the number of cycles.
  int64_t finish() {
    int64_t start = spm.cycle();
    auto busy = [&] {
      for (const SpmUser& u : users) {
        if (!u.todo.empty() || !u.expected.empty()) return true;
      }
      return false;
    };
    while (busy()) cycle();
    return spm.cycle() - start;
  }

  std::vector<SpmUser> users;
  Clocked<Spm> spm;

 private:
  int address_bits_ = 1;
};

}  // namespace tnpu
