// fusion.h - Operator fusion: decides which ops run back to back inside the scratchpad.
#pragma once

#include <string>
#include <vector>

#include "ch01_graph/graph.h"

namespace tnpu {

// A chain of ops executed as one unit. Only the first input(s) and the final output of
// the chain live in DRAM; everything in between stays in the scratchpad.
struct Group {
  std::vector<int> nodes;  // indices into Graph::nodes, each one feeds the next
};

// Groups all int8 compute nodes. With enable == false every op gets its own group.
std::vector<Group> fuse_ops(const Graph& g, bool enable);

// Cuts the last op off groups[index] and makes it a group of its own (inserted right after).
void split_group(std::vector<Group>& groups, int index);

// "conv1+relu1+pool1"
std::string group_name(const Graph& g, const Group& group);

// Activation values the group reads from DRAM (weights are not included).
std::vector<int> group_inputs(const Graph& g, const Group& group);
int group_output(const Graph& g, const Group& group);

// The inputs of a node that are activations, i.e. not weights or biases.
std::vector<int> activation_inputs(const Graph& g, const Node& n);

}  // namespace tnpu
