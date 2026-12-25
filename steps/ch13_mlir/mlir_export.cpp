#include "ch13_mlir/mlir_export.h"

#include <cstring>
#include <map>
#include <sstream>
#include <vector>

namespace tnpu {

class MlirPrinter {
 public:
  MlirPrinter(const Graph& g, bool elide) : g_(g), elide_(elide) {}

  std::string print() {
    check(g_.inputs.size() == 1 && g_.outputs.size() == 1, "export_mlir: one input and one output only");
    const Shape& in = g_.values[g_.inputs[0]].shape;
    const Shape& out = g_.values[g_.outputs[0]].shape;
    ssa_[g_.inputs[0]] = "%arg0";

    body_ << "  %zero = arith.constant 0.0 : f32\n";
    for (const Node& n : g_.nodes) {
      body_ << "\n  // " << n.name << "\n";
      print_node(n);
    }
    std::ostringstream os;
    os << "module {\n"
       << "func.func @model(%arg0: " << type(in) << ") -> " << type(out)
       << " attributes {llvm.emit_c_interface} {\n"
       << body_.str() << "\n  return " << ssa_.at(g_.outputs[0]) << " : " << type(out) << "\n}\n}\n";
    return os.str();
  }

 private:
  // [1, 28, 28, 16] -> "tensor<1x28x28x16xf32>"
  static std::string type(const Shape& s) {
    std::string t = "tensor<";
    for (int d : s) t += std::to_string(d) + "x";
    return t + "f32>";
  }

  std::string fresh() { return "%" + std::to_string(next_++); }

  // Emits "%N = <text>" and returns "%N".
  std::string def(const std::string& text) {
    std::string name = fresh();
    body_ << "  " << name << " = " << text << "\n";
    return name;
  }

  std::string constant(const Tensor& t) {
    if (elide_) return def("arith.constant dense<0.0> : " + type(t.shape));
    // Raw little-endian bytes in hex: exact, and much faster to parse than decimal numbers.
    static const char* digits = "0123456789ABCDEF";
    std::string hex;
    for (float v : t.f32) {
      unsigned char raw[4];
      std::memcpy(raw, &v, 4);
      for (unsigned char c : raw) {
        hex += digits[c >> 4];
        hex += digits[c & 15];
      }
    }
    return def("arith.constant dense<\"0x" + hex + "\"> : " + type(t.shape));
  }

  std::string scalar(const std::string& text) { return def("arith.constant " + text + " : f32"); }

  // A tensor of the given shape with every element set to `value`.
  std::string filled(const Shape& shape, const std::string& value) {
    std::string empty = def("tensor.empty() : " + type(shape));
    return def("linalg.fill ins(" + value + " : f32) outs(" + empty + " : " + type(shape) + ") -> " + type(shape));
  }

  std::string pad(const std::string& x, Shape& shape, int p, const std::string& value) {
    if (p == 0) return x;
    Shape padded = {shape[0], shape[1] + 2 * p, shape[2] + 2 * p, shape[3]};
    std::string ps = std::to_string(p);
    std::string side = "[0, " + ps + ", " + ps + ", 0]";
    std::string r = def("tensor.pad " + x + " low" + side + " high" + side +
                        " {\n  ^bb0(%i: index, %j: index, %k: index, %l: index):\n    tensor.yield " + value +
                        " : f32\n  } : " + type(shape) + " to " + type(padded));
    shape = padded;
    return r;
  }

  // y[i...] = body(x[i...]): the simplest linalg.generic, every loop is parallel.
  std::string elementwise(const std::string& x, const Shape& shape, const std::string& body) {
    std::string dims, iters;
    for (size_t i = 0; i < shape.size(); i++) {
      dims += (i ? ", d" : "d") + std::to_string(i);
      iters += std::string(i ? ", " : "") + "\"parallel\"";
    }
    std::string map = "affine_map<(" + dims + ") -> (" + dims + ")>";
    std::string empty = def("tensor.empty() : " + type(shape));
    return def("linalg.generic {indexing_maps = [" + map + ", " + map + "], iterator_types = [" + iters +
               "]}\n      ins(" + x + " : " + type(shape) + ") outs(" + empty + " : " + type(shape) +
               ") {\n    ^bb0(%in: f32, %out: f32):\n" + body + "    } -> " + type(shape));
  }

  // y[..., c] = x[..., c] + bias[c]
  std::string add_bias(const std::string& x, const Shape& shape, const Tensor& bias) {
    std::string b = constant(bias);
    std::string dims, iters;
    for (size_t i = 0; i < shape.size(); i++) {
      dims += (i ? ", d" : "d") + std::to_string(i);
      iters += std::string(i ? ", " : "") + "\"parallel\"";
    }
    std::string last = "d" + std::to_string(shape.size() - 1);
    return def("linalg.generic {indexing_maps = [affine_map<(" + dims + ") -> (" + last + ")>, affine_map<(" +
               dims + ") -> (" + dims + ")>], iterator_types = [" + iters + "]}\n      ins(" + b + " : " +
               type(bias.shape) + ") outs(" + x + " : " + type(shape) +
               ") {\n    ^bb0(%in: f32, %out: f32):\n      %s = arith.addf %in, %out : f32\n"
               "      linalg.yield %s : f32\n    } -> " + type(shape));
  }

  static std::string window_attrs(int stride) {
    std::string s = std::to_string(stride);
    return " {dilations = dense<1> : tensor<2xi64>, strides = dense<" + s + "> : tensor<2xi64>}";
  }

  void print_node(const Node& n) {
    const Shape& out = g_.values[n.output].shape;
    Shape in = g_.values[n.inputs[0]].shape;
    std::string x = ssa_.at(n.inputs[0]);
    std::string r;
    bool nhwc = n.attrs.layout == Layout::NHWC;

    switch (n.op) {
      case OpKind::Transpose: {
        std::string perm;
        for (size_t i = 0; i < n.attrs.perm.size(); i++) perm += (i ? ", " : "") + std::to_string(n.attrs.perm[i]);
        std::string empty = def("tensor.empty() : " + type(out));
        r = def("linalg.transpose ins(" + x + " : " + type(in) + ") outs(" + empty + " : " + type(out) +
                ") permutation = [" + perm + "]");
        break;
      }
      case OpKind::Conv2D: {
        check(nhwc, "export_mlir: run optimize_graph first");
        const Tensor& w = g_.values[n.inputs[1]].data;
        std::string px = pad(x, in, n.attrs.pad, "%zero");
        std::string wv = constant(w);
        std::string init = filled(out, "%zero");
        // fhwc = weight order [filters (out), height, width, channels (in)]: the same as ours.
        std::string c = def("linalg.conv_2d_nhwc_fhwc" + window_attrs(n.attrs.stride) + "\n      ins(" + px + ", " +
                            wv + " : " + type(in) + ", " + type(w.shape) + ") outs(" + init + " : " + type(out) +
                            ") -> " + type(out));
        r = add_bias(c, out, g_.values[n.inputs[2]].data);
        break;
      }
      case OpKind::Gemm: {
        const Tensor& w = g_.values[n.inputs[1]].data;
        Shape flat = {1, static_cast<int>(num_elements(in))};
        if (in.size() == 4) {
          x = def("tensor.collapse_shape " + x + " [[0], [1, 2, 3]] : " + type(in) + " into " + type(flat));
        }
        Tensor wt = transpose(w, {1, 0});  // matmul computes [1, in] x [in, out]
        std::string wv = constant(wt);
        std::string init = filled(out, "%zero");
        std::string m = def("linalg.matmul ins(" + x + ", " + wv + " : " + type(flat) + ", " + type(wt.shape) +
                            ") outs(" + init + " : " + type(out) + ") -> " + type(out));
        r = add_bias(m, out, g_.values[n.inputs[2]].data);
        break;
      }
      case OpKind::Relu:
        r = elementwise(x, out, "      %m = arith.maximumf %in, %zero : f32\n      linalg.yield %m : f32\n");
        break;
      case OpKind::Add: {
        std::string empty = def("tensor.empty() : " + type(out));
        r = def("linalg.add ins(" + x + ", " + ssa_.at(n.inputs[1]) + " : " + type(out) + ", " + type(out) +
                ") outs(" + empty + " : " + type(out) + ") -> " + type(out));
        break;
      }
      case OpKind::MaxPool:
      case OpKind::AvgPool: {
        check(nhwc, "export_mlir: run optimize_graph first");
        bool is_max = n.op == OpKind::MaxPool;
        std::string start = is_max ? scalar("0xFF800000") : "%zero";  // -infinity for max
        std::string px = pad(x, in, n.attrs.pad, start);
        Shape window = {n.attrs.kernel, n.attrs.kernel};
        std::string init = filled(out, start);
        std::string win = def("tensor.empty() : " + type(window));
        r = def(std::string(is_max ? "linalg.pooling_nhwc_max" : "linalg.pooling_nhwc_sum") +
                window_attrs(n.attrs.stride) + "\n      ins(" + px + ", " + win + " : " + type(in) + ", " +
                type(window) + ") outs(" + init + " : " + type(out) + ") -> " + type(out));
        if (!is_max) {
          std::string area = scalar(std::to_string(n.attrs.kernel * n.attrs.kernel) + ".0");
          r = elementwise(r, out, "      %m = arith.divf %in, " + area + " : f32\n      linalg.yield %m : f32\n");
        }
        break;
      }
      case OpKind::Softmax: {
        check(out.size() == 2 && out[0] == 1, "export_mlir: Softmax expects shape [1, N]");
        std::string e = elementwise(x, out, "      %m = math.exp %in : f32\n      linalg.yield %m : f32\n");
        std::string init = filled({1}, "%zero");
        std::string sum = def("linalg.reduce { arith.addf } ins(" + e + " : " + type(out) + ") outs(" + init + " : " +
                              type({1}) + ") dimensions = [1]");
        std::string c0 = def("arith.constant 0 : index");
        std::string total = def("tensor.extract " + sum + "[" + c0 + "] : " + type({1}));
        r = elementwise(e, out, "      %m = arith.divf %in, " + total + " : f32\n      linalg.yield %m : f32\n");
        break;
      }
      default: check(false, std::string("export_mlir: unsupported op ") + op_name(n.op));
    }
    ssa_[n.output] = r;
  }

  const Graph& g_;
  bool elide_;
  std::ostringstream body_;
  std::map<int, std::string> ssa_;  // our value id -> MLIR name
  int next_ = 0;
};

std::string export_mlir(const Graph& g, bool elide_weights) { return MlirPrinter(g, elide_weights).print(); }

}  // namespace tnpu
