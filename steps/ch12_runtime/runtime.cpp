#include "ch12_runtime/runtime.h"

#include <cstdio>

#include "ch03_interpreter/host_kernels.h"

namespace tnpu {

static Tensor run_host_step(const HostStep& s, const Tensor& x) {
  switch (s.op) {
    case HostOp::Transpose: return transpose(x, s.perm);
    case HostOp::Reshape: return reshape(x, s.shape);
    case HostOp::Quantize:
      return s.channel_scales.empty() ? quantize_tensor(x, s.scale) : quantize_tensor(x, s.channel_scales);
    case HostOp::Dequantize: return dequantize_tensor(x, s.scale);
    case HostOp::Softmax: return softmax(x);
  }
  check(false, "unknown host step");
  return {};
}

// Validates sizes before anything is allocated from them.
static int64_t checked_dram_size(const Program& p) {
  const int64_t kMaxDram = int64_t{1} << 31;
  check(p.dram_bytes >= static_cast<int64_t>(p.constants.size()) && p.dram_bytes <= kMaxDram,
        "program needs an impossible amount of DRAM");
  check(p.hw.spm_bytes > 0 && p.hw.mxu_rows > 0 && p.hw.mxu_cols > 0 && p.hw.vpu_lanes > 0 &&
            p.hw.dram_bytes_per_cycle > 0,
        "program has an invalid hardware description");
  return p.dram_bytes;
}

std::unique_ptr<Device> make_simulator(const HwConfig& hw, int64_t dram_bytes) {
  return std::make_unique<Simulator>(hw, dram_bytes);
}

Session::Session(const std::vector<Program>& programs, const DeviceFactory& make)
    : programs_(programs), device_(make(programs.at(0).hw, checked_dram_size(programs.at(0)))) {
  const Program& first = programs_[0];
  for (const Program& p : programs_) {
    check(p.dram_bytes == first.dram_bytes && (&p == &first || p.constants.empty()),
          "these programs were not compiled together");
    check_races(p.instrs);
  }
  device_->write_dram(0, first.constants.data(), static_cast<int64_t>(first.constants.size()));
}

Tensor Session::run(int which, const Tensor& input, int position) {
  const Program& program = programs_.at(static_cast<size_t>(which));
  check(position >= 0 && position <= program.max_position, "there is no room at position " + std::to_string(position));
  check(input.dtype == DType::F32 && input.shape == program.input_shape,
        "expected an f32 input of shape " + shape_str(program.input_shape) + ", got " +
            shape_str(input.shape));
  Tensor x = input;
  for (const HostStep& s : program.pre) x = run_host_step(s, x);
  check(x.dtype == DType::I8, "the accelerator input must be int8");
  device_->write_dram(program.input_addr, x.i8.data(), x.size());

  stats_ = device_->run(program.instrs, position);
  if (program.output_shape.empty()) return {};  // it only filled the cache

  raw_output_ = make_tensor(DType::I8, program.output_shape);
  device_->read_dram(program.output_addr, raw_output_.i8.data(), raw_output_.size());
  Tensor y = raw_output_;
  for (const HostStep& s : program.post) y = run_host_step(s, y);
  return y;
}

std::string format_stats(const SimStats& s) {
  char buf[256];
  std::snprintf(buf, sizeof buf, "total %lld cycles, %lld MACs, DRAM read %lld B, written %lld B\n",
                static_cast<long long>(s.total_cycles), static_cast<long long>(s.macs),
                static_cast<long long>(s.dram_read_bytes), static_cast<long long>(s.dram_write_bytes));
  std::string out = buf;
  for (int e = 0; e < kNumEngines; e++) {
    double percent = s.total_cycles > 0 ? 100.0 * s.busy_cycles[e] / s.total_cycles : 0.0;
    std::snprintf(buf, sizeof buf, "  %s busy %7lld cycles (%5.1f%%)\n", engine_name(e),
                  static_cast<long long>(s.busy_cycles[e]), percent);
    out += buf;
  }
  return out;
}

}  // namespace tnpu
