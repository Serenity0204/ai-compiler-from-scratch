#include "ch07_fusion/fusion.h"

#include <algorithm>

#include "ch05_quantize/quantize.h"  // npu_supports()

namespace tnpu {

std::vector<int> activation_inputs(const Graph& g, const Node& n) {
  std::vector<int> result;
  for (int in : n.inputs) {
    if (!g.values[in].is_const) result.push_back(in);
  }
  return result;
}

// Ops that may continue a chain: they work on small pieces of the previous result.
static bool can_follow(OpKind op) {
  return op == OpKind::Relu || op == OpKind::Add || op == OpKind::MaxPool || op == OpKind::AvgPool ||
         op == OpKind::CausalSoftmax || op == OpKind::Gelu;
}

// Slice, Concat and Append (chapters 19 and 20) only describe where data is: nothing to run.
static bool is_view_op(OpKind op) {
  return op == OpKind::Slice || op == OpKind::Concat || op == OpKind::Append;
}

std::vector<Group> fuse_ops(const Graph& g, bool enable) {
  std::vector<Group> groups;
  std::vector<bool> taken(g.nodes.size(), false);

  for (size_t i = 0; i < g.nodes.size(); i++) {
    const Node& first = g.nodes[i];
    bool on_npu = npu_supports(first.op) && g.values[first.output].dtype == DType::I8;
    if (!on_npu || taken[i] || is_view_op(first.op)) continue;

    Group group;
    group.nodes.push_back(static_cast<int>(i));
    taken[i] = true;

    // Grow the chain downwards as long as it is legal.
    while (enable) {
      int out = g.nodes[group.nodes.back()].output;
      // Rule 1: the intermediate result must have exactly one user. Otherwise somebody
      // else needs it in DRAM as well, and nothing is saved.
      if (!g.has_single_use(out)) break;
      int next = g.users_of(out)[0];
      // Rule 2: the next op must be able to work tile by tile on the VPU.
      if (!can_follow(g.nodes[next].op) || taken[next]) break;
      group.nodes.push_back(next);
      taken[next] = true;
    }
    groups.push_back(group);
  }

  // A chain that ends in an Add must run after the producer of the other operand.
  // Sorting by the *last* node keeps the groups in topological order.
  std::sort(groups.begin(), groups.end(),
            [](const Group& a, const Group& b) { return a.nodes.back() < b.nodes.back(); });
  return groups;
}

void split_group(std::vector<Group>& groups, int index) {
  check(groups[index].nodes.size() > 1, "split_group: a single op cannot be split");
  Group tail;
  tail.nodes.push_back(groups[index].nodes.back());
  groups[index].nodes.pop_back();
  groups.insert(groups.begin() + index + 1, tail);
}

std::string group_name(const Graph& g, const Group& group) {
  std::string s;
  for (int n : group.nodes) s += (s.empty() ? "" : "+") + g.nodes[n].name;
  return s;
}

int group_output(const Graph& g, const Group& group) { return g.nodes[group.nodes.back()].output; }

std::vector<int> group_inputs(const Graph& g, const Group& group) {
  std::vector<int> result;
  int chain = -1;  // the value passed along inside the chain
  for (int n : group.nodes) {
    for (int in : activation_inputs(g, g.nodes[n])) {
      bool seen = std::find(result.begin(), result.end(), in) != result.end();
      if (in != chain && !seen) result.push_back(in);
    }
    chain = g.nodes[n].output;
  }
  return result;
}

}  // namespace tnpu
