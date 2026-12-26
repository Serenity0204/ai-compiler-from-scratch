// Chapter 10 demo: from a tiling plan to instructions and their dependencies.
#include <cstdio>
#include <cstdlib>
#include <set>

#include "common/demo_util.h"
#include "ch10_codegen/dependencies.h"
#include "ch10_codegen/codegen.h"

using namespace tnpu;

// Names the kinds of dependency between an earlier and a later instruction.
static std::string kind(const Instr& early, const Instr& late) {
  std::set<std::string> kinds;
  for (const MemRange& a : memory_accesses(early)) {
    for (const MemRange& b : memory_accesses(late)) {
      if (a.in_spm != b.in_spm || a.begin >= b.end || b.begin >= a.end) continue;
      if (a.is_write && b.is_write) kinds.insert("WAW");
      else if (a.is_write) kinds.insert("RAW");
      else if (b.is_write) kinds.insert("WAR");
    }
  }
  std::string s;
  for (const std::string& k : kinds) s += (s.empty() ? "" : "+") + k;
  return s;
}

int main() {
  Graph g = load_int8_model("cnn");
  HwConfig hw;
  std::vector<Group> groups = {fuse_ops(g, true)[1]};  // conv2 + relu2

  // Two tiles without double buffering, to keep the listing short.
  TilingPlan plan = build_tiling(g, groups[0], hw, 14, 16, true, false);
  DramLayout layout;
  ConstantPool constants;
  layout_constants(g, groups, layout, constants);
  int64_t next = static_cast<int64_t>(constants.bytes().size());
  for (int v : {group_inputs(g, groups[0])[0], group_output(g, groups[0])}) {
    layout.value[v] = next;
    next += num_elements(g.values[v].shape);
  }

  std::printf("== 1. Scratchpad buffers ==\n");
  const char* names[] = {"input", "operand", "weight", "params", "temp"};
  for (const SpmBuffer& b : plan.buffers) {
    std::printf("  %-7s 0x%04x  %5d B  tiles %d..%d\n", names[static_cast<int>(b.kind)], static_cast<int>(b.offset),
                static_cast<int>(b.bytes), b.first_tile, b.last_tile);
  }

  std::vector<Instr> code = generate_group(g, groups[0], plan, layout, hw, false);
  std::printf("\n== 2. Instructions ==\n");
  for (size_t i = 0; i < code.size(); i++) std::printf("%2d  %s\n", static_cast<int>(i), to_string(code[i]).c_str());

  std::printf("\n== 3. Dependencies ==\n");
  std::vector<std::vector<int>> deps = build_dependencies(code);
  for (size_t j = 0; j < code.size(); j++) {
    if (deps[j].empty()) continue;
    std::printf("%2d needs", static_cast<int>(j));
    for (int i : deps[j]) std::printf("  %d(%s)", i, kind(code[i], code[j]).c_str());
    std::printf("\n");
  }
  return 0;
}
