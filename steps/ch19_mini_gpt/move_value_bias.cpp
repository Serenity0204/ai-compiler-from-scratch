// A graph pass for models like GPT-2, whose V has a bias. Declared in ch04_passes/passes.h.
//
// Swapping the operands of V = x * W^T (chapter 17) is impossible while there is a bias. But every
// row of the attention weights A adds up to 1, so
//     A * (V + b) = A * V + b
// and the bias can be added after the attention instead, where our MatMul does it for free.
#include "ch04_passes/passes.h"

namespace tnpu {

static bool from_softmax(const Graph& g, int value) {
  int p = g.producer_of(value);
  return p >= 0 && g.nodes[p].op == OpKind::CausalSoftmax;
}

// Handles one V. `swapped` is the Transpose behind it, cut into one Slice per head.
static bool move_bias(Graph& g, int v, int swapped) {
  struct Head {
    int mix;            // the MatMul that computes A * V of this head
    int begin, length;  // which features of V it uses
  };
  std::vector<Head> heads;
  int width = g.values[g.nodes[v].output].shape[2];

  auto add_mix = [&](int node, int value, int begin, int length) {
    const Node& n = g.nodes[node];
    if (n.op != OpKind::MatMul || n.inputs.size() != 2 || n.inputs[1] != value) return false;
    if (!from_softmax(g, n.inputs[0]) || n.attrs.alpha != 1.0f) return false;
    heads.push_back({node, begin, length});
    return true;
  };
  for (int user : g.users_of(g.nodes[swapped].output)) {
    const Node& n = g.nodes[user];
    if (n.op != OpKind::Slice) {  // a single head uses all of V
      if (!add_mix(user, g.nodes[swapped].output, 0, width)) return false;
      continue;
    }
    if (n.attrs.axis != 1 || g.is_output(n.output)) return false;
    for (int mix : g.users_of(n.output)) {
      if (!add_mix(mix, n.output, n.attrs.begin, n.attrs.length)) return false;
    }
  }

  const Tensor bias = g.values[g.nodes[v].inputs[2]].data;
  for (const Head& h : heads) {
    Tensor part = make_tensor(DType::F32, {h.length});
    for (int i = 0; i < h.length; i++) part.f32[i] = bias.f32[h.begin + i];
    int id = g.add_constant(g.nodes[h.mix].name + ".value_bias", part);
    g.nodes[h.mix].inputs.push_back(id);
  }
  g.nodes[v].inputs.pop_back();
  return !heads.empty();
}

bool move_value_bias(Graph& g) {
  bool changed = false;
  for (size_t i = 0; i < g.nodes.size(); i++) {
    const Node& n = g.nodes[i];
    bool has_bias = n.op == OpKind::MatMul && n.inputs.size() == 3 && g.values[n.inputs[2]].is_const;
    if (!has_bias || !g.has_single_use(n.output)) continue;
    int user = g.users_of(n.output)[0];
    const Node& t = g.nodes[user];
    if (t.op != OpKind::Transpose || t.attrs.perm != std::vector<int>{0, 2, 1} || g.is_output(t.output)) continue;
    if (move_bias(g, static_cast<int>(i), user)) changed = true;
  }
  return changed;
}

}  // namespace tnpu
