#include "ch06_simulator/isa.h"

#include <cstdio>
#include <cstring>

namespace tnpu {

const char* engine_name(int engine) {
  const char* names[] = {"DMA", "MXU", "VPU"};
  return engine >= 0 && engine < kNumEngines ? names[engine] : "?";
}

const char* opcode_name(Opcode op) {
  switch (op) {
    case Opcode::DmaLoad: return "load";
    case Opcode::DmaStore: return "store";
    case Opcode::Conv: return "conv";
    case Opcode::VecAdd: return "add";
    case Opcode::VecRelu: return "relu";
    case Opcode::VecMaxPool: return "maxpool";
    case Opcode::VecAvgPool: return "avgpool";
    case Opcode::VecSoftmax: return "softmax";
    case Opcode::VecLookup: return "lookup";
    case Opcode::VecLayerNorm: return "norm";
  }
  return "?";
}

Engine engine_of(Opcode op) {
  if (op == Opcode::DmaLoad || op == Opcode::DmaStore) return DMA;
  if (op == Opcode::Conv) return MXU;
  return VPU;
}

static int64_t div_ceil(int64_t a, int64_t b) { return (a + b - 1) / b; }

static const int64_t kDivideCycles = 16;      // the VPU's integer divider
static const int64_t kRootCycles = 16;        // integer square root, one bit per cycle
static const int64_t kExpTableBytes = 1024;   // 256 x int32

// Chapter 31: formulas for the circuit in steps/ch30_chip, with 4 lanes in its nonlinear unit. They
// contain what the simple ones below leave out: loading weights and tables, and working in passes.
static int64_t measured_cycles(const Instr& in) {
  const int64_t lanes = 4;
  int64_t vectors = div_ceil(in.out_c, 16), beats = div_ceil(in.out_c, lanes);
  switch (in.op) {
    case Opcode::Conv: {
      int64_t rows = std::min(in.out_h, 128 / in.out_w), cycles = 0, pixels = 0;
      int64_t passes = int64_t{in.kernel} * in.kernel * div_ceil(in.in_c, 16);
      for (int c = 0; c < in.out_c; c += 16) {
        for (int h = 0; h < in.out_h; h += static_cast<int>(rows)) {
          pixels = std::min<int64_t>(rows, in.out_h - h) * in.out_w;
          cycles += passes * std::max<int64_t>(pixels, std::min(16, in.out_c - c));  // the next weights take as long
        }
      }
      return 58 + cycles + cycles / 25 + pixels;  // now and then the array waits; the last results are written
    }
    case Opcode::VecAdd: {
      int64_t constants = in.per_channel ? div_ceil(in.out_c, 2) : 0;
      return 12 + constants + (in.per_channel ? int64_t{in.out_h} * in.out_w * vectors : div_ceil(int64_t{in.out_h} * in.out_w * in.out_c, 16));
    }
    case Opcode::VecLookup:
      return 32 + div_ceil(int64_t{in.out_h} * in.out_w * in.out_c, lanes);
    case Opcode::VecSoftmax:  // per row: the largest number, the sum, the division, the results
      return 67 + in.out_h * (vectors + 2 * beats + 43);
    case Opcode::VecLayerNorm:
      return 4 + in.out_c + in.out_h * (2 * beats + 63);
    default:
      return 0;  // like the simple formula
  }
}

int64_t instr_cycles(const HwConfig& hw, const Instr& in) {
  if (hw.measured && measured_cycles(in) > 0) return measured_cycles(in);
  int64_t out_elements = int64_t{in.out_h} * in.out_w * in.out_c;
  int64_t window = int64_t{in.kernel} * in.kernel;

  switch (in.op) {
    case Opcode::DmaLoad:
    case Opcode::DmaStore: {
      // One contiguous block is streamed at full bandwidth. Separate pieces are not:
      // each one is rounded up to whole bus transfers.
      bool contiguous = in.rows == 1 || in.dram_stride == in.row_bytes;
      int64_t beats = contiguous
                          ? div_ceil(int64_t{in.rows} * in.row_bytes, hw.dram_bytes_per_cycle)
                          : in.rows * div_ceil(in.row_bytes, hw.dram_bytes_per_cycle);
      return hw.dma_startup + beats;
    }
    case Opcode::Conv:
      // Per cycle the array handles mxu_rows input channels x mxu_cols output channels.
      return hw.mxu_startup + int64_t{in.out_h} * in.out_w * window *
                                  div_ceil(in.in_c, hw.mxu_rows) * div_ceil(in.out_c, hw.mxu_cols);
    case Opcode::VecAdd:
    case Opcode::VecRelu:
    case Opcode::VecLookup:
      return hw.vpu_startup + div_ceil(out_elements, hw.vpu_lanes);
    case Opcode::VecMaxPool:
    case Opcode::VecAvgPool:
      return hw.vpu_startup + div_ceil(out_elements * window, hw.vpu_lanes);
    case Opcode::VecSoftmax:
      // Per row: find the maximum, add up the exponentials, divide once, scale the results.
      return hw.vpu_startup +
             int64_t{in.out_h} * in.out_w * (3 * div_ceil(in.out_c, hw.vpu_lanes) + kDivideCycles);
    case Opcode::VecLayerNorm:
      // Per row: add up x and x^2, one root, one division, then two multiplications per number.
      return hw.vpu_startup + int64_t{in.out_h} * in.out_w *
                                  (3 * div_ceil(in.out_c, hw.vpu_lanes) + kRootCycles + kDivideCycles);
  }
  return 0;
}

std::string to_string(const Instr& in) {
  char buf[256];
  const char* eng = engine_name(engine_of(in.op));
  const char* name = opcode_name(in.op);
  switch (in.op) {
    case Opcode::DmaLoad:
      std::snprintf(buf, sizeof buf, "%s %-8s dram:0x%05x -> spm:0x%04x  %dx%dB stride %d", eng, name,
                    in.dram, in.dst, in.rows, in.row_bytes, in.dram_stride);
      break;
    case Opcode::DmaStore:
      std::snprintf(buf, sizeof buf, "%s %-8s spm:0x%04x -> dram:0x%05x  %dx%dB stride %d", eng, name,
                    in.src, in.dram, in.rows, in.row_bytes, in.dram_stride);
      break;
    case Opcode::Conv:
      std::snprintf(buf, sizeof buf,
                    "%s %-8s in:0x%04x %dx%dx%d wgt:0x%04x prm:0x%04x -> 0x%04x %dx%dx%d k%d s%d pt%d pl%d%s",
                    eng, name, in.src, in.in_h, in.in_w, in.in_c, in.src2, in.params, in.dst, in.out_h,
                    in.out_w, in.out_c, in.kernel, in.stride, in.pad_top, in.pad_left,
                    in.clamp_min == 0 ? " +relu" : "");
      break;
    case Opcode::VecAdd:
      std::snprintf(buf, sizeof buf, "%s %-8s a:0x%04x b:0x%04x -> 0x%04x %dx%dx%d%s", eng, name, in.src,
                    in.src2, in.dst, in.out_h, in.out_w, in.out_c, in.clamp_min == 0 ? " +relu" : "");
      if (in.per_channel != 0) std::snprintf(buf + std::strlen(buf), sizeof buf - std::strlen(buf), " table:0x%04x", in.params);
      break;
    case Opcode::VecSoftmax:
      std::snprintf(buf, sizeof buf, "%s %-8s in:0x%04x exp:0x%04x -> 0x%04x %dx%dx%d valid %d..%d", eng, name,
                    in.src, in.params, in.dst, in.out_h, in.out_w, in.out_c, in.valid, in.valid + in.out_h - 1);
      break;
    case Opcode::VecLookup:
    case Opcode::VecLayerNorm:
      std::snprintf(buf, sizeof buf, "%s %-8s in:0x%04x table:0x%04x -> 0x%04x %dx%dx%d", eng, name, in.src,
                    in.params, in.dst, in.out_h, in.out_w, in.out_c);
      break;
    default:
      std::snprintf(buf, sizeof buf, "%s %-8s in:0x%04x %dx%dx%d -> 0x%04x %dx%dx%d k%d s%d", eng, name,
                    in.src, in.in_h, in.in_w, in.in_c, in.dst, in.out_h, in.out_w, in.out_c, in.kernel,
                    in.stride);
  }
  std::string s = buf;
  if (in.dram_step > 0) s += "  +" + std::to_string(in.dram_step) + "B per position";
  for (int e = 0; e < kNumEngines; e++) {
    if (in.wait[e] > 0) s += std::string("  wait(") + engine_name(e) + ">=" + std::to_string(in.wait[e]) + ")";
  }
  return s;
}

std::vector<MemRange> memory_accesses(const Instr& in) {
  std::vector<MemRange> r;
  auto spm = [&](bool write, int64_t begin, int64_t size) {
    r.push_back({true, write, begin, begin + size});
  };
  int64_t in_bytes = int64_t{in.in_h} * in.in_w * in.in_c;
  int64_t out_bytes = int64_t{in.out_h} * in.out_w * in.out_c;

  switch (in.op) {
    case Opcode::DmaLoad:
    case Opcode::DmaStore: {
      bool load = in.op == Opcode::DmaLoad;
      // For strided copies this is the bounding range: conservative, but always safe.
      // The position is only known at run time: assume that every position is possible.
      int64_t dram_end = in.dram + int64_t{in.rows - 1} * in.dram_stride + in.row_bytes + in.dram_span;
      r.push_back({false, !load, in.dram, dram_end});
      spm(load, load ? in.dst : in.src, int64_t{in.rows} * in.row_bytes);
      break;
    }
    case Opcode::Conv:
      spm(false, in.src, in_bytes);
      spm(false, in.src2, int64_t{in.out_c} * in.kernel * in.kernel * in.in_c);
      spm(false, in.params, int64_t{in.out_c} * 12);
      spm(true, in.dst, out_bytes);
      break;
    case Opcode::VecAdd:
      spm(false, in.src, out_bytes);
      spm(false, in.src2, out_bytes);
      if (in.per_channel != 0) spm(false, in.params, int64_t{in.out_c} * 12);
      spm(true, in.dst, out_bytes);
      break;
    case Opcode::VecRelu:
    case Opcode::VecMaxPool:
    case Opcode::VecAvgPool:
      spm(false, in.src, in_bytes);
      spm(true, in.dst, out_bytes);
      break;
    case Opcode::VecSoftmax:
      spm(false, in.src, in_bytes);
      spm(false, in.params, kExpTableBytes);
      spm(true, in.dst, out_bytes);
      break;
    case Opcode::VecLookup:
      spm(false, in.src, in_bytes);
      spm(false, in.params, 256);
      spm(true, in.dst, out_bytes);
      break;
    case Opcode::VecLayerNorm:
      spm(false, in.src, in_bytes);
      spm(false, in.params, 16 + int64_t{in.out_c} * 16);
      spm(true, in.dst, out_bytes);
      break;
  }
  return r;
}

bool conflicts(const std::vector<MemRange>& a, const std::vector<MemRange>& b) {
  for (const MemRange& x : a) {
    for (const MemRange& y : b) {
      if (x.in_spm != y.in_spm) continue;
      if (!x.is_write && !y.is_write) continue;  // two reads never conflict
      if (x.begin < y.end && y.begin < x.end) return true;
    }
  }
  return false;
}

}  // namespace tnpu
