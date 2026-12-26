#include "ch05_quantize/quantize.h"

#include <algorithm>
#include <cmath>

#include "ch03_interpreter/host_kernels.h"
#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quant_math.h"

namespace tnpu {

// ---------------------------------------------------------------- fixed point

void to_fixed_point(double real, int32_t& mult, int32_t& shift) {
  check(real > 0 && std::isfinite(real), "to_fixed_point: multiplier must be positive and finite");
  int exponent = 0;
  double fraction = std::frexp(real, &exponent);  // real = fraction * 2^exponent, 0.5 <= fraction < 1
  int64_t m = std::llround(fraction * (int64_t{1} << 31));
  if (m == (int64_t{1} << 31)) {  // rounding pushed the fraction up to 1.0
    m /= 2;
    exponent++;
  }
  int64_t s = 31 - exponent;
  while (s > 62) {  // extremely small multiplier: give up precision, not correctness
    m = (m + 1) / 2;
    s--;
  }
  check(s >= 1, "to_fixed_point: multiplier is too large");
  mult = static_cast<int32_t>(m);
  shift = static_cast<int32_t>(s);
}

void to_fixed_point_pair(double a, double b, int32_t& mult_a, int32_t& mult_b, int32_t& shift) {
  int32_t unused = 0;
  to_fixed_point(std::max(a, b), unused, shift);  // the larger one decides the shift
  double factor = std::ldexp(1.0, shift);
  mult_a = static_cast<int32_t>(std::min<int64_t>(std::llround(a * factor), INT32_MAX));
  mult_b = static_cast<int32_t>(std::min<int64_t>(std::llround(b * factor), INT32_MAX));
}

// ---------------------------------------------------------------- calibration

std::map<int, float> calibrate(const Graph& g, const std::vector<Tensor>& samples) {
  check(!samples.empty(), "calibrate: need at least one sample");
  std::map<int, float> max_abs;
  for (const Tensor& sample : samples) {
    std::vector<Tensor> inputs = {sample};
    for (size_t i = 1; i < g.inputs.size(); i++) inputs.push_back(make_tensor(DType::F32, g.values[g.inputs[i]].shape));
    std::map<int, Tensor> all = run_graph_all(g, inputs);
    for (const auto& entry : all) {
      float& m = max_abs[entry.first];  // starts at 0
      for (float v : entry.second.f32) m = std::max(m, std::fabs(v));
    }
  }
  return max_abs;
}

// ---------------------------------------------------------------- quantization

bool npu_supports(OpKind op) {
  return op == OpKind::Conv2D || op == OpKind::Gemm || op == OpKind::Relu ||
         op == OpKind::MaxPool || op == OpKind::AvgPool || op == OpKind::Add ||
         op == OpKind::MatMul || op == OpKind::CausalSoftmax || op == OpKind::Gelu ||
         op == OpKind::LayerNorm || op == OpKind::Slice || op == OpKind::Concat ||
         op == OpKind::Append;
}

static float scale_for(float max_abs) {
  return max_abs > 0 ? max_abs / 127.0f : 1.0f / 127.0f;  // all-zero tensor: any scale works
}

// Ops whose int8 kernel does not rescale: the output must use the input's scale.
static bool keeps_scale(OpKind op) {
  return op == OpKind::Relu || op == OpKind::MaxPool || op == OpKind::Slice;
}

static std::map<int, float> choose_scales(const Graph& g, const std::map<int, float>& max_abs) {
  std::map<int, float> scale;
  for (const auto& entry : max_abs) scale[entry.first] = scale_for(entry.second);

  // The inputs of a Concat will share one piece of memory, so they must share one scale.
  for (const Node& n : g.nodes) {
    if (n.op != OpKind::Concat) continue;
    for (int in : n.inputs) scale[in] = scale[n.output];
  }

  for (const Node& n : g.nodes) {
    // A cache holds rows of earlier runs and new ones: all of them need the same scale.
    if (n.op == OpKind::Append) scale[n.inputs[0]] = scale[n.output] = scale[n.inputs[1]];
    // If the only user is a Relu, negative values will be thrown away. Do not spend
    // int8 range on them: adopt the range measured *after* the Relu.
    std::vector<int> users = g.users_of(n.output);
    bool into_relu = g.has_single_use(n.output) && g.nodes[users[0]].op == OpKind::Relu;
    if (into_relu && !keeps_scale(n.op)) scale[n.output] = scale[g.nodes[users[0]].output];
    if (keeps_scale(n.op)) scale[n.output] = scale[n.inputs[0]];
    if (n.op == OpKind::CausalSoftmax) scale[n.output] = scale_for(1.0f);  // probabilities: 0 to 1
  }
  return scale;
}

// Quantizes weight and bias of a Conv2D / Gemm / MatMul, one scale per output channel.
// The int8 output may have one scale per channel, too (chapter 22).
static void quantize_weights(Graph& q, Node& n, const Tensor& w, const Tensor& b, double s_in,
                             const std::vector<float>& s_out) {
  int channels = w.shape[0];
  int64_t per_channel = w.size() / channels;
  Tensor qw = make_tensor(DType::I8, w.shape);
  Tensor qb = make_tensor(DType::I32, b.shape);
  n.attrs.mult.resize(channels);
  n.attrs.shift.resize(channels);

  for (int c = 0; c < channels; c++) {
    const float* src = w.f32.data() + c * per_channel;
    float biggest = 0.0f;
    for (int64_t i = 0; i < per_channel; i++) biggest = std::max(biggest, std::fabs(src[i]));
    double s_w = scale_for(biggest);
    double s_bias = s_in * s_w;  // scale of the int32 accumulator

    for (int64_t i = 0; i < per_channel; i++) {
      int64_t v = std::llround(src[i] / s_w);
      qw.i8[c * per_channel + i] = clamp_i8(v, -127, 127);
    }
    double bias = std::round(b.f32[c] / s_bias);
    qb.i32[c] = static_cast<int32_t>(std::min(1e9, std::max(-1e9, bias)));
    to_fixed_point(s_bias / s_out[s_out.size() == 1 ? 0 : c], n.attrs.mult[c], n.attrs.shift[c]);
  }
  n.inputs.resize(3);
  n.inputs[1] = q.add_constant(n.name + ".qweight", qw);
  n.inputs[2] = q.add_constant(n.name + ".qbias", qb);
}

// Chapter 22: an input with one scale per feature. Feature i of x is stored as x_i / s_i, so
//   w_i * x_i = (w_i * s_i) * (x_i / s_i)
// and the scales can be hidden in the weights. For the rest, the input then has the scale 1.
static Tensor absorb_scales(Tensor w, const std::vector<float>& scales) {
  for (int64_t i = 0; i < w.size(); i++) w.f32[i] *= scales[static_cast<size_t>(i % w.shape.back())];
  return w;
}

// Quantizes a constant with one single scale.
static int quantize_constant(Graph& q, const Value& v, const Tensor& data, float& s) {
  float biggest = 0.0f;
  for (float x : data.f32) biggest = std::max(biggest, std::fabs(x));
  s = scale_for(biggest);
  int id = q.add_constant(v.name + ".q", quantize_tensor(data, s));
  q.values[id].scale = s;
  return id;
}

Graph quantize_graph(const Graph& g, const std::map<int, float>& max_abs) { return quantize_graph(g, Ranges{max_abs, {}}); }

Graph quantize_graph(const Graph& g, const Ranges& ranges) {
  std::map<int, float> scale = choose_scales(g, ranges.max_abs);
  // The scales of a value: one per feature (chapter 22), or just one.
  auto scales_of = [&](int id) {
    auto it = ranges.feature_max.find(id);
    if (it == ranges.feature_max.end()) return std::vector<float>{scale.at(id)};
    std::vector<float> s;
    for (float m : it->second) s.push_back(scale_for(m));
    return s;
  };
  auto is_wide = [&](int id) { return ranges.feature_max.count(id) > 0; };

  Graph q;
  q.name = g.name + "_int8";
  std::map<int, int> as_f32;  // old value id -> id of its f32 version in q
  std::map<int, int> as_i8;   // old value id -> id of its int8 version in q

  for (int id : g.inputs) {
    int input = q.add_input(g.values[id].name, g.values[id].shape);
    if (g.is_cache(id)) {  // stays on the accelerator, so it never becomes f32
      q.values[input].dtype = DType::I8;
      q.values[input].scale = scale.at(id);
      as_i8[id] = input;
    } else {
      as_f32[id] = input;
    }
  }

  // Fetch a value in the wanted type, inserting a conversion the first time it is needed.
  auto get_f32 = [&](int id) {
    if (as_f32.count(id) == 0) {
      as_f32[id] = g.values[id].is_const
                       ? q.add_constant(g.values[id].name, g.values[id].data)
                       : q.add_node(OpKind::Dequantize, g.values[id].name + ".f32", {as_i8.at(id)});
    }
    return as_f32[id];
  };
  auto get_i8 = [&](int id) {
    if (as_i8.count(id) == 0) {
      check(!g.values[id].is_const, "quantize: constant activations are not supported");
      as_i8[id] = q.add_node(OpKind::Quantize, g.values[id].name + ".i8", {as_f32.at(id)});
      q.values[as_i8[id]].scale = scale.at(id);
      if (is_wide(id)) q.values[as_i8[id]].channel_scales = scales_of(id);
    }
    return as_i8[id];
  };

  for (const Node& n : g.nodes) {
    if (!npu_supports(n.op)) {
      std::vector<int> inputs;
      for (int in : n.inputs) inputs.push_back(get_f32(in));
      as_f32[n.output] = q.add_node(n.op, n.name, inputs, n.attrs);
      continue;
    }

    Node qn = n;
    float s_out = scale.at(n.output);
    std::vector<float> all_out = scales_of(n.output);
    float s_in = 0.0f;
    if (g.values[n.inputs[0]].is_const) {  // only MatMul(weight, x), see chapter 17
      const Value& w = g.values[n.inputs[0]];
      bool wide = is_wide(n.inputs[1]);
      qn.inputs[0] = quantize_constant(q, w, wide ? absorb_scales(w.data, scales_of(n.inputs[1])) : w.data, s_in);
    } else {
      s_in = scale.at(n.inputs[0]);
      qn.inputs[0] = get_i8(n.inputs[0]);
    }

    if (n.op == OpKind::Conv2D || n.op == OpKind::Gemm) {
      const Value& w = g.values[n.inputs[1]];
      const Value& b = g.values[n.inputs[2]];
      check(w.is_const && b.is_const, n.name + ": weight and bias must be constants");
      quantize_weights(q, qn, w.data, b.data, s_in, all_out);
    }
    if (n.op == OpKind::MatMul) {
      // Multiplying by alpha costs nothing: it disappears into the requantization multiplier.
      double s_scaled = static_cast<double>(s_in) * n.attrs.alpha;
      const Value& b = g.values[n.inputs[1]];
      int columns = g.values[n.output].shape[2];
      qn.attrs.alpha = 1.0f;
      if (b.is_const) {  // a fully connected layer, applied to every token
        Tensor bias = n.inputs.size() > 2 ? g.values[n.inputs[2]].data : make_tensor(DType::F32, {columns});
        if (is_wide(n.inputs[0])) {
          quantize_weights(q, qn, absorb_scales(b.data, scales_of(n.inputs[0])), bias, n.attrs.alpha, all_out);
        } else {
          quantize_weights(q, qn, b.data, bias, s_scaled, all_out);
        }
      } else {  // both inputs are only known at run time: one multiplier for everything
        qn.inputs[1] = get_i8(n.inputs[1]);
        double s_product = s_scaled * (is_wide(n.inputs[1]) ? 1.0f : scale.at(n.inputs[1]));
        int32_t mult = 0, shift = 0;
        to_fixed_point(s_product / s_out, mult, shift);
        if (n.inputs.size() > 2) {
          Tensor bias = make_tensor(DType::I32, {columns});
          for (int c = 0; c < columns; c++) {
            double v = std::round(g.values[n.inputs[2]].data.f32[c] / s_product);
            bias.i32[c] = static_cast<int32_t>(std::min(1e9, std::max(-1e9, v)));
          }
          qn.inputs[2] = q.add_constant(n.name + ".qbias", bias);
        }
        qn.attrs.mult.assign(columns, mult);
        qn.attrs.shift.assign(columns, shift);
      }
    }
    if (n.op == OpKind::CausalSoftmax) {
      Tensor table = make_tensor(DType::I32, {kExpTableSize});
      table.i32 = make_exp_table(s_in);
      qn.inputs.push_back(q.add_constant(n.name + ".exp_table", table));
    }
    if (n.op == OpKind::Concat || n.op == OpKind::Append) {
      for (size_t i = 1; i < n.inputs.size(); i++) qn.inputs[i] = get_i8(n.inputs[i]);
    }
    if (n.op == OpKind::Gelu) {
      // An int8 input has only 256 possible values: compute all the answers now.
      Tensor all = make_tensor(DType::F32, {256}), table;
      for (int i = 0; i < 256; i++) all.f32[i] = s_in * static_cast<float>(i - 128);
      table = quantize_tensor(eval_node(g, n, {&all}), s_out);
      qn.inputs.push_back(q.add_constant(n.name + ".table", table));
    }
    if (n.op == OpKind::LayerNorm) {
      const Value &gain = g.values[n.inputs[1]], &shift = g.values[n.inputs[2]];
      check(gain.is_const && shift.is_const, n.name + ": gain and shift must be constants");
      std::vector<int32_t> words = make_layer_norm_table(gain.data.f32, shift.data.f32, n.attrs.eps,
                                                         scales_of(n.inputs[0]), all_out);
      Tensor table = make_tensor(DType::I32, {static_cast<int>(words.size())});
      table.i32 = words;
      qn.inputs = {qn.inputs[0], q.add_constant(n.name + ".table", table)};
    }
    if (n.op == OpKind::Add) {
      qn.inputs[1] = get_i8(n.inputs[1]);
      if (is_wide(n.output)) {
        std::vector<float> a = scales_of(n.inputs[0]), b = scales_of(n.inputs[1]);
        for (size_t c = 0; c < all_out.size(); c++) {
          double ra = double{a[a.size() == 1 ? 0 : c]} / all_out[c], rb = double{b[b.size() == 1 ? 0 : c]} / all_out[c];
          int32_t mult_a = 0, mult_b = 0, shift = 0;
          to_fixed_point_pair(ra, rb, mult_a, mult_b, shift);
          qn.attrs.mult.insert(qn.attrs.mult.end(), {mult_a, mult_b});
          qn.attrs.shift.push_back(shift);
        }
        as_i8[n.output] = q.add_node(qn.op, qn.name, qn.inputs, qn.attrs);
        q.values[as_i8[n.output]].scale = s_out;
        q.values[as_i8[n.output]].channel_scales = all_out;
        continue;
      }
      double ratio_a = static_cast<double>(s_in) / s_out;
      double ratio_b = static_cast<double>(scale.at(n.inputs[1])) / s_out;
      qn.attrs.mult.resize(2);
      qn.attrs.shift.resize(1);
      to_fixed_point_pair(ratio_a, ratio_b, qn.attrs.mult[0], qn.attrs.mult[1], qn.attrs.shift[0]);
    }
    if (n.op == OpKind::AvgPool) {
      double window = static_cast<double>(n.attrs.kernel) * n.attrs.kernel;
      qn.attrs.mult.resize(1);
      qn.attrs.shift.resize(1);
      to_fixed_point(s_in / (window * s_out), qn.attrs.mult[0], qn.attrs.shift[0]);
    }

    as_i8[n.output] = q.add_node(qn.op, qn.name, qn.inputs, qn.attrs);
    q.values[as_i8[n.output]].scale = s_out;
    if (is_wide(n.output)) q.values[as_i8[n.output]].channel_scales = all_out;
  }

  for (int id : g.outputs) {
    int p = g.producer_of(id);
    bool cache = p >= 0 && g.nodes[p].op == OpKind::Append;
    q.outputs.push_back(cache ? as_i8.at(id) : get_f32(id));
  }
  verify(q);
  return q;
}

}  // namespace tnpu
