// How large do the numbers get? Declared in ch05_quantize/quantize.h.
#include <algorithm>
#include <cmath>

#include "ch03_interpreter/interpreter.h"
#include "ch05_quantize/quantize.h"

namespace tnpu {

// Can this op give every feature of its result a different scale?
static bool can_write(const Graph& g, int value) {
  int p = g.producer_of(value);
  if (p < 0) return !g.is_cache(value) && !g.values[value].is_const;  // the host quantizes the input
  const Node& n = g.nodes[p];
  return n.op == OpKind::LayerNorm || n.op == OpKind::Add || (n.op == OpKind::MatMul && g.values[n.inputs[1]].is_const);
}

// Can this op read a value with different scales?
static bool can_read(const Graph& g, const Node& n, int value) {
  if (n.op == OpKind::LayerNorm) return true;
  if (n.op == OpKind::Add) return can_write(g, n.output);
  if (n.op != OpKind::MatMul) return false;
  int other = n.inputs[0] == value ? n.inputs[1] : n.inputs[0];
  return g.values[other].is_const;  // the weights absorb the scales
}

static bool can_have_feature_scales(const Graph& g, int value) {
  if (g.values[value].shape.size() != 3 || g.is_output(value) || !can_write(g, value)) return false;
  std::vector<int> users = g.users_of(value);
  return !users.empty() && std::all_of(users.begin(), users.end(), [&](int u) { return can_read(g, g.nodes[u], value); });
}

std::vector<int> values_with_feature_scales(const Graph& g) {
  std::vector<int> ids;
  for (int id = 0; id < static_cast<int>(g.values.size()); id++) {
    if (!g.values[id].is_const && can_have_feature_scales(g, id)) ids.push_back(id);
  }
  return ids;
}

// The limit that `keep` of all absolute values do not exceed.
static float limit_for(const Tensor& x, double keep) {
  std::vector<float> size;
  for (float v : x.f32) size.push_back(std::fabs(v));
  size_t rank = std::min(size.size() - 1, static_cast<size_t>(keep * static_cast<double>(size.size())));
  std::nth_element(size.begin(), size.begin() + static_cast<int64_t>(rank), size.end());
  return size[rank];
}

Ranges measure_ranges(const Graph& g, const std::vector<Tensor>& samples, const QuantOptions& options) {
  check(!samples.empty(), "measure_ranges: need at least one sample");
  Ranges r;
  std::vector<int> wide, cut;
  if (options.per_feature) wide = values_with_feature_scales(g);
  for (const Node& n : g.nodes) {
    if (n.op == OpKind::Gelu && options.keep < 1.0) cut.insert(cut.end(), {n.inputs[0], n.output});
  }
  std::map<int, float> limit;  // average over the samples
  for (const Tensor& sample : samples) {
    std::vector<Tensor> inputs = {sample};
    for (size_t i = 1; i < g.inputs.size(); i++) inputs.push_back(make_tensor(DType::F32, g.values[g.inputs[i]].shape));
    std::map<int, Tensor> all = run_graph_all(g, inputs);
    for (const auto& entry : all) {
      float& m = r.max_abs[entry.first];
      for (float v : entry.second.f32) m = std::max(m, std::fabs(v));
    }
    for (int id : wide) {
      const Tensor& x = all.at(id);
      std::vector<float>& m = r.feature_max[id];
      m.resize(static_cast<size_t>(x.shape[2]), 0.0f);
      for (size_t i = 0; i < x.f32.size(); i++) m[i % m.size()] = std::max(m[i % m.size()], std::fabs(x.f32[i]));
    }
    for (int id : cut) limit[id] += limit_for(all.at(id), options.keep) / static_cast<float>(samples.size());
  }
  for (const auto& entry : limit) r.max_abs[entry.first] = entry.second;
  return r;
}

}  // namespace tnpu
