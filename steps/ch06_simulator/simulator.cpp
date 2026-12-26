#include "ch06_simulator/simulator.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "ch03_interpreter/parallel.h"
#include "ch05_quantize/quant_math.h"
#include "ch01_graph/tensor.h"  // check()

namespace tnpu {

Simulator::Simulator(const HwConfig& hw, int64_t dram_bytes)
    : hw_(hw), dram_(dram_bytes, 0), spm_(hw.spm_bytes, 0) {}

void Simulator::write_dram(int64_t addr, const void* data, int64_t bytes) {
  check(addr >= 0 && addr + bytes <= static_cast<int64_t>(dram_.size()), "write_dram out of range");
  if (bytes > 0) std::memcpy(dram_.data() + addr, data, bytes);
}

void Simulator::read_dram(int64_t addr, void* data, int64_t bytes) const {
  check(addr >= 0 && addr + bytes <= static_cast<int64_t>(dram_.size()), "read_dram out of range");
  if (bytes > 0) std::memcpy(data, dram_.data() + addr, bytes);
}

// ---------------------------------------------------------------- what instructions do

void Simulator::execute(const Instr& in) {
  // Bounds check first, so that a compiler bug gives an error instead of silent garbage.
  for (const MemRange& r : memory_accesses(in)) {
    int64_t limit = static_cast<int64_t>(r.in_spm ? spm_.size() : dram_.size());
    if (r.begin < 0 || r.end > limit) check(false, "memory access out of range: " + to_string(in));
  }
  Engine e = engine_of(in.op);
  if (e == DMA) exec_dma(in);
  if (e == MXU) exec_conv(in);
  if (e == VPU) exec_vector(in);
}

void Simulator::exec_dma(const Instr& in) {
  int64_t moved = int64_t{position_} * in.dram_step;
  check(moved <= in.dram_span, "this position does not exist in: " + to_string(in));
  for (int r = 0; r < in.rows; r++) {
    int64_t dram_at = in.dram + moved + int64_t{r} * in.dram_stride;
    int64_t spm_at = int64_t{r} * in.row_bytes;
    if (in.op == Opcode::DmaLoad) {
      std::memcpy(&spm_[in.dst + spm_at], &dram_[dram_at], in.row_bytes);
    } else {
      std::memcpy(&dram_[dram_at], &spm_[in.src + spm_at], in.row_bytes);
    }
  }
}

void Simulator::exec_conv(const Instr& in) {
  const int8_t* input = &spm_[in.src];
  const int8_t* weights = &spm_[in.src2];
  int8_t* output = &spm_[in.dst];
  int64_t weight_row = int64_t{in.kernel} * in.in_c;        // one kernel row, all input channels
  int64_t weight_channel = weight_row * in.kernel;          // one output channel

  int64_t work = int64_t{in.out_c} * in.out_h * in.out_w * weight_channel;
  parallel_for(in.out_c, work, [&](int first, int last) {
  for (int oc = first; oc < last; oc++) {
    int32_t p[3];  // bias, mult, shift
    std::memcpy(p, &spm_[in.params + oc * 12], 12);
    const int8_t* w = weights + oc * weight_channel;

    for (int oh = 0; oh < in.out_h; oh++) {
      for (int ow = 0; ow < in.out_w; ow++) {
        int32_t acc = p[0];
        for (int kh = 0; kh < in.kernel; kh++) {
          int ih = oh * in.stride + kh - in.pad_top;
          if (ih < 0 || ih >= in.in_h) continue;  // zero padding
          for (int kw = 0; kw < in.kernel; kw++) {
            int iw = ow * in.stride + kw - in.pad_left;
            if (iw < 0 || iw >= in.in_w) continue;
            const int8_t* x = input + (int64_t{ih} * in.in_w + iw) * in.in_c;
            const int8_t* wk = w + kh * weight_row + int64_t{kw} * in.in_c;
            for (int ic = 0; ic < in.in_c; ic++) acc += int32_t{x[ic]} * wk[ic];
          }
        }
        output[(int64_t{oh} * in.out_w + ow) * in.out_c + oc] =
            clamp_i8(requantize(acc, p[1], p[2]), in.clamp_min, in.clamp_max);
      }
    }
  }
  });
}

void Simulator::exec_vector(const Instr& in) {
  const int8_t* a = &spm_[in.src];
  int8_t* out = &spm_[in.dst];
  int64_t n = int64_t{in.out_h} * in.out_w * in.out_c;

  if (in.op == Opcode::VecAdd) {
    const int8_t* b = &spm_[in.src2];
    if (in.per_channel != 0) {
      std::vector<int32_t> table(static_cast<size_t>(in.out_c) * 3);
      std::memcpy(table.data(), &spm_[in.params], table.size() * 4);
      for (int64_t i = 0; i < n; i++) {
        const int32_t* p = &table[static_cast<size_t>(i % in.out_c) * 3];  // {mult_a, mult_b, shift}
        int64_t sum = int64_t{a[i]} * p[0] + int64_t{b[i]} * p[1];
        out[i] = clamp_i8(rounding_shift(sum, p[2]), in.clamp_min, in.clamp_max);
      }
      return;
    }
    for (int64_t i = 0; i < n; i++) {
      int64_t sum = int64_t{a[i]} * in.mult_a + int64_t{b[i]} * in.mult_b;
      out[i] = clamp_i8(rounding_shift(sum, in.shift), in.clamp_min, in.clamp_max);
    }
    return;
  }
  if (in.op == Opcode::VecRelu) {
    for (int64_t i = 0; i < n; i++) out[i] = std::max<int8_t>(a[i], 0);
    return;
  }
  if (in.op == Opcode::VecSoftmax) {
    int32_t table[kExpTableSize];
    std::memcpy(table, &spm_[in.params], sizeof table);
    check(in.valid + position_ + in.out_h - 1 <= in.out_c, "softmax: the text is too long");
    for (int row = 0; row < in.out_h; row++) {
      int64_t at = int64_t{row} * in.out_c;
      softmax_row_i8(a + at, in.out_c, in.valid + position_ + row, table, out + at);
    }
    return;
  }
  if (in.op == Opcode::VecLookup) {
    const int8_t* table = &spm_[in.params];
    for (int64_t i = 0; i < n; i++) out[i] = table[int{a[i]} + 128];
    return;
  }
  if (in.op == Opcode::VecLayerNorm) {
    std::vector<int32_t> table(static_cast<size_t>(kLayerNormHeader + in.out_c * kLayerNormWords));
    std::memcpy(table.data(), &spm_[in.params], table.size() * 4);
    for (int row = 0; row < in.out_h; row++) {
      int64_t at = int64_t{row} * in.out_c;
      layer_norm_row_i8(a + at, in.out_c, table.data(), out + at);
    }
    return;
  }
  // Pooling.
  bool is_max = in.op == Opcode::VecMaxPool;
  for (int oh = 0; oh < in.out_h; oh++) {
    for (int ow = 0; ow < in.out_w; ow++) {
      for (int c = 0; c < in.out_c; c++) {
        int32_t best = -128, sum = 0;
        for (int kh = 0; kh < in.kernel; kh++) {
          for (int kw = 0; kw < in.kernel; kw++) {
            int ih = oh * in.stride + kh - in.pad_top, iw = ow * in.stride + kw - in.pad_left;
            if (ih < 0 || ih >= in.in_h || iw < 0 || iw >= in.in_w) continue;
            int32_t v = a[(int64_t{ih} * in.in_w + iw) * in.in_c + c];
            best = std::max(best, v);
            sum += v;
          }
        }
        int64_t r = is_max ? best : requantize(sum, in.mult_a, in.shift);
        out[(int64_t{oh} * in.out_w + ow) * in.out_c + c] = clamp_i8(r, in.clamp_min, in.clamp_max);
      }
    }
  }
}

// ---------------------------------------------------------------- when instructions run

SimStats simulate_timing(const HwConfig& hw, const std::vector<Instr>& program) {
  SimStats s;
  // finish[e][k] = cycle at which the k-th instruction of engine e completes.
  std::vector<int64_t> finish[kNumEngines];

  for (size_t i = 0; i < program.size(); i++) {
    const Instr& in = program[i];
    int e = engine_of(in.op);

    int64_t start = finish[e].empty() ? 0 : finish[e].back();  // the engine must be free...
    for (int other = 0; other < kNumEngines; other++) {        // ...and all waits satisfied
      int count = in.wait[other];
      if (count == 0) continue;
      check(count <= static_cast<int>(finish[other].size()),
            "deadlock: instruction " + std::to_string(i) + " waits for a later instruction");
      start = std::max(start, finish[other][count - 1]);
    }
    int64_t cycles = instr_cycles(hw, in);
    finish[e].push_back(start + cycles);

    s.trace.push_back({static_cast<int>(i), e, start, start + cycles});
    s.busy_cycles[e] += cycles;
    s.total_cycles = std::max(s.total_cycles, start + cycles);
    int64_t moved = int64_t{in.rows} * in.row_bytes;
    if (in.op == Opcode::DmaLoad) s.dram_read_bytes += moved;
    if (in.op == Opcode::DmaStore) s.dram_write_bytes += moved;
    if (in.op == Opcode::Conv) {
      s.macs += int64_t{in.out_h} * in.out_w * in.out_c * in.kernel * in.kernel * in.in_c;
    }
  }
  return s;
}

SimStats Simulator::run(const std::vector<Instr>& program, int position) {
  check(position >= 0, "the position must not be negative");
  position_ = position;
  for (const Instr& in : program) execute(in);
  return simulate_timing(hw_, program);
}

// ---------------------------------------------------------------- race detection

std::vector<VectorClock> compute_clocks(const std::vector<Instr>& program) {
  std::vector<VectorClock> clocks(program.size());
  std::vector<int> per_engine[kNumEngines];  // program indices of each engine's instructions

  for (size_t i = 0; i < program.size(); i++) {
    int e = engine_of(program[i].op);
    VectorClock& c = clocks[i];
    // If instruction p finished, then so did everything p itself waited for.
    auto inherit = [&](int engine, int count) {
      if (count == 0) return;
      const VectorClock& before = clocks[per_engine[engine][count - 1]];
      for (int k = 0; k < kNumEngines; k++) c.done[k] = std::max(c.done[k], before.done[k]);
      c.done[engine] = std::max(c.done[engine], count);
    };
    inherit(e, static_cast<int>(per_engine[e].size()));  // the previous one on this engine
    for (int k = 0; k < kNumEngines; k++) {
      check(program[i].wait[k] <= static_cast<int>(per_engine[k].size()),
            "deadlock: instruction " + std::to_string(i) + " waits for a later instruction");
      inherit(k, program[i].wait[k]);
    }
    per_engine[e].push_back(static_cast<int>(i));
  }
  return clocks;
}

void check_races(const std::vector<Instr>& program) {
  std::vector<VectorClock> clocks = compute_clocks(program);
  std::vector<std::vector<MemRange>> access;
  std::vector<int> position;  // position[i]: i is the position-th instruction of its engine
  int count[kNumEngines] = {0, 0, 0};
  for (const Instr& in : program) {
    access.push_back(memory_accesses(in));
    position.push_back(count[engine_of(in.op)]++);
  }
  for (size_t j = 0; j < program.size(); j++) {
    for (size_t i = 0; i < j; i++) {
      bool ordered = clocks[j].done[engine_of(program[i].op)] > position[i];
      if (!ordered && conflicts(access[i], access[j])) {
        check(false, "data race between instructions " + std::to_string(i) + " and " +
                         std::to_string(j) + ":\n  " + to_string(program[i]) + "\n  " +
                         to_string(program[j]));
      }
    }
  }
}

}  // namespace tnpu
