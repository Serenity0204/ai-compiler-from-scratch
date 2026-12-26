// int8 kernels. All arithmetic is integer; the only floats are in Quantize / Dequantize
// (host_kernels.cpp).
#include <algorithm>

#include "ch03_interpreter/host_kernels.h"
#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"

namespace tnpu {

static Tensor conv2d_i8(const Tensor& x, const Tensor& w, const Tensor& b, const Attrs& a,
                        const Shape& out_shape) {
  Tensor out = make_tensor(DType::I8, out_shape);
  ActivationView in = view_activation(x.shape, a.layout);
  ActivationView ov = view_activation(out_shape, a.layout);
  std::vector<int64_t> ws = row_major_strides(w.shape);
  bool nhwc = a.layout == Layout::NHWC;
  int kernel = nhwc ? w.shape[1] : w.shape[2];
  int64_t w_h = nhwc ? ws[1] : ws[2], w_w = nhwc ? ws[2] : ws[3], w_i = nhwc ? ws[3] : ws[1];

  for (int oc = 0; oc < ov.channels; oc++) {
    for (int oh = 0; oh < ov.height; oh++) {
      for (int ow = 0; ow < ov.width; ow++) {
        int32_t acc = b.i32[oc];
        for (int kh = 0; kh < kernel; kh++) {
          int ih = oh * a.stride + kh - a.pad;
          if (ih < 0 || ih >= in.height) continue;
          for (int kw = 0; kw < kernel; kw++) {
            int iw = ow * a.stride + kw - a.pad;
            if (iw < 0 || iw >= in.width) continue;
            for (int ic = 0; ic < in.channels; ic++) {
              int32_t xv = x.i8[ih * in.stride_h + iw * in.stride_w + ic * in.stride_c];
              int32_t wv = w.i8[oc * ws[0] + kh * w_h + kw * w_w + ic * w_i];
              acc += xv * wv;
            }
          }
        }
        out.i8[oh * ov.stride_h + ow * ov.stride_w + oc * ov.stride_c] =
            clamp_i8(requantize(acc, a.mult[oc], a.shift[oc]), -128, 127);
      }
    }
  }
  return out;
}

static Tensor gemm_i8(const Tensor& x, const Tensor& w, const Tensor& b, const Attrs& a) {
  int out_n = w.shape[0], in_n = w.shape[1];
  Tensor out = make_tensor(DType::I8, {1, out_n});
  for (int o = 0; o < out_n; o++) {
    int32_t acc = b.i32[o];
    for (int i = 0; i < in_n; i++) {
      acc += static_cast<int32_t>(x.i8[i]) * w.i8[static_cast<int64_t>(o) * in_n + i];
    }
    out.i8[o] = clamp_i8(requantize(acc, a.mult[o], a.shift[o]), -128, 127);
  }
  return out;
}

static Tensor pool_i8(const Tensor& x, const Attrs& a, const Shape& out_shape, bool is_max) {
  Tensor out = make_tensor(DType::I8, out_shape);
  ActivationView in = view_activation(x.shape, a.layout);
  ActivationView ov = view_activation(out_shape, a.layout);
  for (int c = 0; c < ov.channels; c++) {
    for (int oh = 0; oh < ov.height; oh++) {
      for (int ow = 0; ow < ov.width; ow++) {
        int32_t best = -128, sum = 0;
        for (int kh = 0; kh < a.kernel; kh++) {
          for (int kw = 0; kw < a.kernel; kw++) {
            int ih = oh * a.stride + kh - a.pad, iw = ow * a.stride + kw - a.pad;
            if (ih < 0 || ih >= in.height || iw < 0 || iw >= in.width) continue;
            int32_t xv = x.i8[ih * in.stride_h + iw * in.stride_w + c * in.stride_c];
            best = std::max(best, xv);
            sum += xv;
          }
        }
        // For average pooling, the division by kernel^2 is folded into mult/shift.
        int64_t r = is_max ? best : requantize(sum, a.mult[0], a.shift[0]);
        out.i8[oh * ov.stride_h + ow * ov.stride_w + c * ov.stride_c] = clamp_i8(r, -128, 127);
      }
    }
  }
  return out;
}

Tensor eval_node_int8(const Graph& g, const Node& n, const std::vector<const Tensor*>& in) {
  const Value& out_value = g.values[n.output];
  const Attrs& a = n.attrs;

  switch (n.op) {
    case OpKind::Quantize:
      if (!out_value.channel_scales.empty()) return quantize_tensor(*in[0], out_value.channel_scales);
      return quantize_tensor(*in[0], out_value.scale);
    case OpKind::Dequantize: return dequantize_tensor(*in[0], g.values[n.inputs[0]].scale);
    case OpKind::Conv2D: return conv2d_i8(*in[0], *in[1], *in[2], a, out_value.shape);
    case OpKind::Gemm: return gemm_i8(*in[0], *in[1], *in[2], a);
    case OpKind::MaxPool: return pool_i8(*in[0], a, out_value.shape, true);
    case OpKind::AvgPool: return pool_i8(*in[0], a, out_value.shape, false);
    case OpKind::Relu: {
      Tensor out = *in[0];
      for (int8_t& v : out.i8) v = std::max<int8_t>(v, 0);
      return out;
    }
    case OpKind::Add: {
      Tensor out = make_tensor(DType::I8, out_value.shape);
      if (a.shift.size() > 1) {  // chapter 22: {mult_a, mult_b, shift} for every feature
        int64_t features = static_cast<int64_t>(a.shift.size());
        for (int64_t i = 0; i < out.size(); i++) {
          int64_t c = i % features;
          int64_t sum = int64_t{in[0]->i8[i]} * a.mult[2 * c] + int64_t{in[1]->i8[i]} * a.mult[2 * c + 1];
          out.i8[i] = clamp_i8(rounding_shift(sum, a.shift[c]), -128, 127);
        }
        return out;
      }
      for (int64_t i = 0; i < out.size(); i++) {
        int64_t sum = static_cast<int64_t>(in[0]->i8[i]) * a.mult[0] +
                      static_cast<int64_t>(in[1]->i8[i]) * a.mult[1];
        out.i8[i] = clamp_i8(rounding_shift(sum, a.shift[0]), -128, 127);
      }
      return out;
    }
    default: break;
  }
  check(false, std::string("interpreter: no int8 kernel for ") + op_name(n.op));
  return {};
}

}  // namespace tnpu
