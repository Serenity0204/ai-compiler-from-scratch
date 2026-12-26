// axi_dram.h - The DRAM, written in C++. It is the other end of the AXI4 bus.
//
// A model, not a circuit: it answers `latency` cycles after a request, then sends one beat per cycle.
// It also checks that the other side keeps the rules of the bus.
#pragma once

#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "ch01_graph/tensor.h"  // check()

namespace tnpu {

const int kBeat = 8;  // bytes per beat

struct DramConfig {
  int latency = 24;     // cycles from a request to its first answer
  int max_waiting = 8;  // so many requests are accepted before the first one is answered
  std::function<bool()> stall = [] { return false; };  // asked for every signal in every cycle
};

struct DramStats {
  int64_t read_bursts = 0, read_beats = 0, write_bursts = 0, write_beats = 0;
};

class AxiDram {
 public:
  explicit AxiDram(size_t bytes, DramConfig config = DramConfig()) : config(std::move(config)), bytes_(bytes, 0) {}

  // Before the clock edge, first half: puts the signals of the DRAM on the bus.
  template <class Bus>
  void drive(Bus& bus) {
    bus->ar_ready = static_cast<int>(reads_.size()) < config.max_waiting && !config.stall();
    bus->aw_ready = static_cast<int>(writes_.size()) < config.max_waiting && !config.stall();
    bus->w_ready = !config.stall();

    // Once valid is 1, it stays 1 until the other side takes the data.
    r_valid_ = r_valid_ || (!reads_.empty() && now_ >= reads_.front().ready_at && !config.stall());
    bus->r_valid = r_valid_;
    bus->r_data = 0xBADBADBADBADBAD;  // nobody may use this
    bus->r_resp = bus->r_last = 0;
    if (r_valid_) {
      const Burst& b = reads_.front();
      set_id(bus, b.id, 0);
      bool exists = b.address + kBeat <= bytes_.size();
      uint64_t data = 0;
      if (exists) std::memcpy(&data, &bytes_[b.address], kBeat);
      bus->r_data = data;
      bus->r_resp = exists ? 0 : 3;  // 3 = "nobody lives at this address"
      bus->r_last = b.beats_left == 1;
    }
    b_valid_ = b_valid_ || (!confirmations_.empty() && now_ >= confirmations_.front().ready_at && !config.stall());
    bus->b_valid = b_valid_;
    bus->b_resp = b_valid_ ? confirmations_.front().resp : 0;
  }

  // Before the clock edge, second half: sees what the other side sent.
  template <class Bus>
  void sample(Bus& bus) {
    if (bus->ar_valid && bus->ar_ready) {
      reads_.push_back(burst(bus->ar_addr, bus->ar_len));
      reads_.back().id = get_id(bus, 0);
      stats.read_bursts++;
    }
    if (r_valid_ && bus->r_ready) {
      r_valid_ = false;
      stats.read_beats++;
      reads_.front().address += kBeat;
      if (--reads_.front().beats_left == 0) reads_.pop_front();
    }
    if (bus->aw_valid && bus->aw_ready) {
      writes_.push_back(burst(bus->aw_addr, bus->aw_len));
      stats.write_bursts++;
    }
    if (bus->w_valid && bus->w_ready) data_.push_back({bus->w_data, bus->w_strb, bus->w_last != 0});
    if (b_valid_ && bus->b_ready) {
      b_valid_ = false;
      confirmations_.pop_front();
    }
    // Addresses and data of a write travel separately. Here they meet.
    while (!writes_.empty() && !data_.empty()) write_beat();
    now_++;
  }

  bool idle() const { return reads_.empty() && writes_.empty() && data_.empty() && confirmations_.empty(); }
  std::vector<uint8_t>& bytes() { return bytes_; }

  DramConfig config;
  DramStats stats;

 private:
  struct Burst {
    size_t address;
    int beats_left;
    int64_t ready_at;
    int id = 0;
  };
  struct Data {
    uint64_t data;
    uint8_t strobes;
    bool last;
  };
  struct Confirmation {
    int64_t ready_at;
    uint8_t resp;
  };

  Burst burst(uint32_t address, int len) {
    int beats = len + 1;
    check(address % kBeat == 0, "AXI: this DRAM wants addresses that are multiples of 8");
    check(address / 4096 == (address + static_cast<uint32_t>(beats) * kBeat - 1) / 4096, "AXI: a burst crosses a 4 KB boundary");
    return {address, beats, now_ + config.latency};
  }

  // Chapter 30: when several circuits share the bus, a request carries a number that says who asked,
  // and the answer carries the same number. The first version is for a bus that has these signals.
  template <class Bus>
  static auto get_id(Bus& bus, int) -> decltype(static_cast<int>(bus->ar_id)) { return bus->ar_id; }
  template <class Bus>
  static int get_id(Bus&, long) { return 0; }
  template <class Bus>
  static auto set_id(Bus& bus, int id, int) -> decltype(static_cast<void>(bus->r_id)) { bus->r_id = static_cast<uint8_t>(id); }
  template <class Bus>
  static void set_id(Bus&, int, long) {}

  void write_beat() {
    Burst& b = writes_.front();
    const Data& d = data_.front();
    check(d.last == (b.beats_left == 1), "AXI: w_last is at the wrong beat");
    bool exists = b.address + kBeat <= bytes_.size();
    for (size_t i = 0; exists && i < kBeat; i++) {
      if (d.strobes >> i & 1) bytes_[b.address + i] = static_cast<uint8_t>(d.data >> (8 * i));
    }
    stats.write_beats++;
    b.address += kBeat;
    if (--b.beats_left == 0) {
      confirmations_.push_back({now_ + config.latency, static_cast<uint8_t>(exists ? 0 : 3)});
      writes_.pop_front();
    }
    data_.pop_front();
  }

  std::vector<uint8_t> bytes_;
  std::deque<Burst> reads_, writes_;
  std::deque<Data> data_;
  std::deque<Confirmation> confirmations_;
  bool r_valid_ = false, b_valid_ = false;
  int64_t now_ = 0;
};

}  // namespace tnpu
