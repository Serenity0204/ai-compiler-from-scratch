#include "ch12_runtime/program.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace tnpu {

const char* host_op_name(HostOp op) {
  switch (op) {
    case HostOp::Transpose: return "transpose";
    case HostOp::Reshape: return "reshape";
    case HostOp::Quantize: return "quantize";
    case HostOp::Dequantize: return "dequantize";
    case HostOp::Softmax: return "softmax";
  }
  return "?";
}

// ---------------------------------------------------------------- field lists
//
// Saving and loading must visit the same fields in the same order. Listing them once,
// as pointers, makes it impossible for the two directions to disagree.

static std::vector<int*> hw_fields(HwConfig& h) {
  return {&h.spm_bytes, &h.mxu_rows, &h.mxu_cols, &h.vpu_lanes,
          &h.dram_bytes_per_cycle, &h.dma_startup, &h.mxu_startup, &h.vpu_startup};
}

static std::vector<int32_t*> instr_fields(Instr& i) {  // everything except the opcode
  return {&i.wait[0], &i.wait[1], &i.wait[2], &i.dram, &i.src, &i.src2, &i.params, &i.dst,
          &i.rows, &i.row_bytes, &i.dram_stride, &i.dram_step, &i.dram_span, &i.in_h, &i.in_w, &i.in_c, &i.out_h, &i.out_w,
          &i.out_c, &i.kernel, &i.stride, &i.pad_top, &i.pad_left, &i.clamp_min, &i.clamp_max,
          &i.mult_a, &i.mult_b, &i.shift, &i.per_channel, &i.valid, &i.tag};
}

static const char kMagic[4] = {'T', 'N', 'P', 'U'};
static const int32_t kVersion = 4;  // 2: instructions of chapter 18. 3: KV cache (20). 4: scales per channel (22)

// ---------------------------------------------------------------- writing

class Writer {
 public:
  explicit Writer(const std::string& path) : f_(path, std::ios::binary) {
    check(f_.good(), "cannot write " + path);
  }
  void raw(const void* data, size_t bytes) { f_.write(static_cast<const char*>(data), bytes); }
  void i32(int32_t v) { raw(&v, 4); }
  void i64(int64_t v) { raw(&v, 8); }
  void f32(float v) { raw(&v, 4); }
  void ints(const std::vector<int>& v) {
    i32(static_cast<int32_t>(v.size()));
    for (int x : v) i32(x);
  }
  void steps(const std::vector<HostStep>& steps) {
    i32(static_cast<int32_t>(steps.size()));
    for (const HostStep& s : steps) {
      i32(static_cast<int32_t>(s.op));
      ints(s.perm);
      ints(s.shape);
      f32(s.scale);
      i32(static_cast<int32_t>(s.channel_scales.size()));
      for (float c : s.channel_scales) f32(c);
    }
  }
  bool ok() { return f_.flush().good(); }

 private:
  std::ofstream f_;
};

void save_program(const Program& p, const std::string& path) {
  Writer w(path);
  w.raw(kMagic, 4);
  w.i32(kVersion);
  w.i32(static_cast<int32_t>(p.name.size()));
  w.raw(p.name.data(), p.name.size());
  HwConfig hw = p.hw;
  for (int* field : hw_fields(hw)) w.i32(*field);
  w.i64(p.dram_bytes);
  w.i64(static_cast<int64_t>(p.constants.size()));
  w.raw(p.constants.data(), p.constants.size());
  w.ints(p.input_shape);
  w.steps(p.pre);
  w.i64(p.input_addr);
  w.i32(static_cast<int32_t>(p.instrs.size()));
  for (Instr in : p.instrs) {
    w.i32(static_cast<int32_t>(in.op));
    for (int32_t* field : instr_fields(in)) w.i32(*field);
  }
  w.i64(p.output_addr);
  w.ints(p.output_shape);
  w.steps(p.post);
  w.i32(p.max_position);
  check(w.ok(), "error while writing " + path);
}

// ---------------------------------------------------------------- reading

class Reader {
 public:
  explicit Reader(const std::string& path) : path_(path) {
    std::ifstream f(path, std::ios::binary);
    check(f.good(), "cannot open " + path);
    data_.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  void raw(void* out, size_t bytes) {
    check(bytes <= data_.size() - at_, path_ + ": file is truncated");
    if (bytes > 0) std::memcpy(out, data_.data() + at_, bytes);
    at_ += bytes;
  }
  int32_t i32() { int32_t v; raw(&v, 4); return v; }
  int64_t i64() { int64_t v; raw(&v, 8); return v; }
  float f32() { float v; raw(&v, 4); return v; }
  // A length read from the file. Never trust it: it could be larger than the file itself.
  size_t count(size_t element_bytes) { return checked(i32(), element_bytes); }
  size_t checked(int64_t n, size_t element_bytes) {
    check(n >= 0 && static_cast<uint64_t>(n) <= (data_.size() - at_) / element_bytes,
          path_ + ": corrupt length");
    return static_cast<size_t>(n);
  }
  std::vector<int> ints() {
    std::vector<int> v(count(4));
    for (int& x : v) x = i32();
    return v;
  }
  std::vector<HostStep> steps() {
    std::vector<HostStep> steps(count(20));
    for (HostStep& s : steps) {
      int32_t op = i32();
      check(op >= 0 && op <= static_cast<int32_t>(HostOp::Softmax), path_ + ": bad host op");
      s.op = static_cast<HostOp>(op);
      s.perm = ints();
      s.shape = ints();
      s.scale = f32();
      s.channel_scales.resize(count(4));
      for (float& c : s.channel_scales) c = f32();
    }
    return steps;
  }

 private:
  std::string path_;
  std::vector<char> data_;
  size_t at_ = 0;
};

Program load_program(const std::string& path) {
  Reader r(path);
  char magic[4];
  r.raw(magic, 4);
  check(std::memcmp(magic, kMagic, 4) == 0, path + " is not a .tnpu file");
  check(r.i32() == kVersion, path + ": unsupported version");

  Program p;
  p.name.resize(r.count(1));
  r.raw(&p.name[0], p.name.size());
  for (int* field : hw_fields(p.hw)) {
    *field = r.i32();
    check(*field >= 0, path + ": bad hardware description");
  }
  p.dram_bytes = r.i64();
  p.constants.resize(r.checked(r.i64(), 1));
  r.raw(p.constants.data(), p.constants.size());
  p.input_shape = r.ints();
  p.pre = r.steps();
  p.input_addr = r.i64();
  p.instrs.resize(r.count(4));
  for (Instr& in : p.instrs) {
    int32_t op = r.i32();
    check(op >= 0 && op <= static_cast<int32_t>(Opcode::VecLayerNorm), path + ": bad opcode");
    in.op = static_cast<Opcode>(op);
    for (int32_t* field : instr_fields(in)) *field = r.i32();
  }
  p.output_addr = r.i64();
  p.output_shape = r.ints();
  p.post = r.steps();
  p.max_position = r.i32();
  return p;
}

// ---------------------------------------------------------------- printing

std::string to_string(const Program& p) {
  std::ostringstream os;
  os << "program " << p.name << ": " << p.instrs.size() << " instructions, " << p.constants.size()
     << " bytes of constants, " << p.dram_bytes << " bytes of DRAM\n";
  auto print_steps = [&](const char* title, const std::vector<HostStep>& steps) {
    os << title;
    for (const HostStep& s : steps) {
      os << " " << host_op_name(s.op);
      if (s.op == HostOp::Transpose) os << shape_str(s.perm);
      if (s.op == HostOp::Reshape) os << shape_str(s.shape);
      if (s.scale > 0) os << "(" << s.scale << ")";
    }
    os << "\n";
  };
  print_steps("host before:", p.pre);
  int count[kNumEngines] = {0, 0, 0};
  for (size_t i = 0; i < p.instrs.size(); i++) {
    int e = engine_of(p.instrs[i].op);
    count[e]++;
    char index[32];
    std::snprintf(index, sizeof index, "%4d  #%-3d ", static_cast<int>(i), count[e]);
    os << index << to_string(p.instrs[i]) << "\n";
  }
  print_steps("host after:", p.post);
  return os.str();
}

}  // namespace tnpu
