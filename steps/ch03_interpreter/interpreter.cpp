#include "ch03_interpreter/interpreter.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "ch03_interpreter/host_kernels.h"

namespace tnpu {

ActivationView view_activation(const Shape& s, Layout layout) {
  check(s.size() == 4 && s[0] == 1, "expected a 4-D tensor with batch size 1, got " + shape_str(s));
  std::vector<int64_t> st = row_major_strides(s);
  if (layout == Layout::NHWC) return {s[1], s[2], s[3], st[1], st[2], st[3]};
  return {s[2], s[3], s[1], st[2], st[3], st[1]};
}

// ---------------------------------------------------------------- f32 kernels

static Tensor conv2d_f32(const Tensor& x, const Tensor& w, const Tensor& b, const Attrs& a,
                         const Shape& out_shape) {
  Tensor out = make_tensor(DType::F32, out_shape);
  ActivationView in = view_activation(x.shape, a.layout);
  ActivationView ov = view_activation(out_shape, a.layout);
  // Weights: [O, I, H, W] in NCHW mode, [O, H, W, I] in NHWC mode.
  std::vector<int64_t> ws = row_major_strides(w.shape);
  bool nhwc = a.layout == Layout::NHWC;
  int kernel = nhwc ? w.shape[1] : w.shape[2];
  int64_t w_h = nhwc ? ws[1] : ws[2], w_w = nhwc ? ws[2] : ws[3], w_i = nhwc ? ws[3] : ws[1];

  for (int oc = 0; oc < ov.channels; oc++) {
    for (int oh = 0; oh < ov.height; oh++) {
      for (int ow = 0; ow < ov.width; ow++) {
        float sum = b.f32[oc];
        for (int kh = 0; kh < kernel; kh++) {
          int ih = oh * a.stride + kh - a.pad;
          if (ih < 0 || ih >= in.height) continue;  // padding contributes zero
          for (int kw = 0; kw < kernel; kw++) {
            int iw = ow * a.stride + kw - a.pad;
            if (iw < 0 || iw >= in.width) continue;
            for (int ic = 0; ic < in.channels; ic++) {
              float xv = x.f32[ih * in.stride_h + iw * in.stride_w + ic * in.stride_c];
              float wv = w.f32[oc * ws[0] + kh * w_h + kw * w_w + ic * w_i];
              sum += xv * wv;
            }
          }
        }
        out.f32[oh * ov.stride_h + ow * ov.stride_w + oc * ov.stride_c] = sum;
      }
    }
  }
  return out;
}

static Tensor gemm_f32(const Tensor& x, const Tensor& w, const Tensor& b) {
  int out_n = w.shape[0], in_n = w.shape[1];
  Tensor out = make_tensor(DType::F32, {1, out_n});
  for (int o = 0; o < out_n; o++) {
    float sum = b.f32[o];
    for (int i = 0; i < in_n; i++) sum += x.f32[i] * w.f32[static_cast<int64_t>(o) * in_n + i];
    out.f32[o] = sum;
  }
  return out;
}

static Tensor batch_norm_f32(const Tensor& x, const Tensor& scale, const Tensor& bias,
                             const Tensor& mean, const Tensor& var, const Attrs& a) {
  Tensor out = make_tensor(DType::F32, x.shape);
  ActivationView v = view_activation(x.shape, a.layout);
  for (int c = 0; c < v.channels; c++) {
    float k = scale.f32[c] / std::sqrt(var.f32[c] + a.eps);
    for (int h = 0; h < v.height; h++) {
      for (int w = 0; w < v.width; w++) {
        int64_t i = h * v.stride_h + w * v.stride_w + c * v.stride_c;
        out.f32[i] = (x.f32[i] - mean.f32[c]) * k + bias.f32[c];
      }
    }
  }
  return out;
}

static Tensor pool_f32(const Tensor& x, const Attrs& a, const Shape& out_shape, bool is_max) {
  Tensor out = make_tensor(DType::F32, out_shape);
  ActivationView in = view_activation(x.shape, a.layout);
  ActivationView ov = view_activation(out_shape, a.layout);
  for (int c = 0; c < ov.channels; c++) {
    for (int oh = 0; oh < ov.height; oh++) {
      for (int ow = 0; ow < ov.width; ow++) {
        float best = -std::numeric_limits<float>::infinity();
        float sum = 0.0f;
        for (int kh = 0; kh < a.kernel; kh++) {
          for (int kw = 0; kw < a.kernel; kw++) {
            int ih = oh * a.stride + kh - a.pad, iw = ow * a.stride + kw - a.pad;
            if (ih < 0 || ih >= in.height || iw < 0 || iw >= in.width) continue;
            float xv = x.f32[ih * in.stride_h + iw * in.stride_w + c * in.stride_c];
            best = std::max(best, xv);
            sum += xv;
          }
        }
        out.f32[oh * ov.stride_h + ow * ov.stride_w + c * ov.stride_c] =
            is_max ? best : sum / static_cast<float>(a.kernel * a.kernel);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- dispatch

Tensor eval_node(const Graph& g, const Node& n, const std::vector<const Tensor*>& in) {
  const Shape& out_shape = g.values[n.output].shape;

  // Pure data movement works for every dtype.
  if (n.op == OpKind::Identity) return *in[0];
  if (n.op == OpKind::Flatten) return reshape(*in[0], out_shape);
  if (n.op == OpKind::Transpose) return transpose(*in[0], n.attrs.perm);
  if (n.op == OpKind::Slice || n.op == OpKind::Concat) return eval_view_node(g, n, in);

  if (n.op == OpKind::Append) return eval_append_node(g, n, in);

  if (n.op == OpKind::MatMul || n.op == OpKind::CausalSoftmax) return eval_attention_node(g, n, in);
  if (n.op == OpKind::Gelu || n.op == OpKind::LayerNorm) return eval_nonlinear_node(g, n, in);

  // Anything that reads or writes int8 goes to the integer kernels.
  if (in[0]->dtype == DType::I8 || n.op == OpKind::Quantize) return eval_node_int8(g, n, in);

  switch (n.op) {
    case OpKind::Conv2D: return conv2d_f32(*in[0], *in[1], *in[2], n.attrs, out_shape);
    case OpKind::Gemm: return gemm_f32(*in[0], *in[1], *in[2]);
    case OpKind::BatchNorm:
      return batch_norm_f32(*in[0], *in[1], *in[2], *in[3], *in[4], n.attrs);
    case OpKind::MaxPool: return pool_f32(*in[0], n.attrs, out_shape, true);
    case OpKind::AvgPool: return pool_f32(*in[0], n.attrs, out_shape, false);
    case OpKind::Softmax: return softmax(*in[0]);
    case OpKind::Relu: {
      Tensor out = *in[0];
      for (float& v : out.f32) v = std::max(v, 0.0f);
      return out;
    }
    case OpKind::Add: {
      Tensor out = *in[0];
      for (int64_t i = 0; i < out.size(); i++) out.f32[i] += in[1]->f32[i];
      return out;
    }
    default: break;
  }
  check(false, std::string("interpreter: no f32 kernel for ") + op_name(n.op));
  return {};
}

std::map<int, Tensor> run_graph_all(const Graph& g, const std::vector<Tensor>& inputs) {
  check(inputs.size() == g.inputs.size(), "run_graph: wrong number of inputs");
  std::map<int, Tensor> computed;
  for (size_t i = 0; i < inputs.size(); i++) {
    check(inputs[i].shape == g.values[g.inputs[i]].shape,
          "run_graph: input shape is " + shape_str(inputs[i].shape) + ", expected " +
              shape_str(g.values[g.inputs[i]].shape));
    computed[g.inputs[i]] = inputs[i];
  }
  // nodes are in topological order, so inputs are always ready.
  for (const Node& n : g.nodes) {
    std::vector<const Tensor*> args;
    for (int id : n.inputs) {
      args.push_back(g.values[id].is_const ? &g.values[id].data : &computed.at(id));
    }
    computed[n.output] = eval_node(g, n, args);
  }
  return computed;
}

Tensor run_graph(const Graph& g, const std::vector<Tensor>& inputs) {
  int out = g.outputs.at(0);
  if (g.values[out].is_const) return g.values[out].data;
  return run_graph_all(g, inputs).at(out);
}

}  // namespace tnpu
