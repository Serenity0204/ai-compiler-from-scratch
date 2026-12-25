#include "ch08_memory/memory_planner.h"

#include <algorithm>

#include "ch01_graph/tensor.h"  // check()

namespace tnpu {

const char* strategy_name(MemStrategy s) {
  switch (s) {
    case MemStrategy::Naive: return "naive";
    case MemStrategy::FirstFit: return "first-fit";
    case MemStrategy::GreedyBySize: return "greedy-by-size";
  }
  return "?";
}

static int64_t align_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

static bool alive_together(const MemBlock& a, const MemBlock& b) {
  return a.first <= b.last && b.first <= a.last;
}

// Finds the lowest offset where `block` fits, given the blocks already placed.
static int64_t lowest_gap(const MemBlock& block, const std::vector<const MemBlock*>& placed,
                          int64_t alignment) {
  // Only blocks alive at the same time are obstacles. Visit them from low to high address.
  std::vector<const MemBlock*> obstacles;
  for (const MemBlock* p : placed) {
    if (alive_together(block, *p)) obstacles.push_back(p);
  }
  std::sort(obstacles.begin(), obstacles.end(),
            [](const MemBlock* a, const MemBlock* b) { return a->offset < b->offset; });

  int64_t candidate = 0;
  for (const MemBlock* o : obstacles) {
    if (candidate + block.size <= o->offset) break;  // the gap before this obstacle is enough
    candidate = std::max(candidate, align_up(o->offset + o->size, alignment));
  }
  return candidate;
}

int64_t plan_memory(std::vector<MemBlock>& blocks, MemStrategy strategy, int64_t alignment) {
  std::vector<MemBlock*> order;
  for (MemBlock& b : blocks) order.push_back(&b);

  // The strategies differ only in the order in which blocks are placed.
  if (strategy == MemStrategy::FirstFit) {
    std::stable_sort(order.begin(), order.end(),
                     [](const MemBlock* a, const MemBlock* b) { return a->first < b->first; });
  }
  if (strategy == MemStrategy::GreedyBySize) {
    std::stable_sort(order.begin(), order.end(),
                     [](const MemBlock* a, const MemBlock* b) { return a->size > b->size; });
  }

  int64_t total = 0;
  std::vector<const MemBlock*> placed;
  for (MemBlock* b : order) {
    b->offset = strategy == MemStrategy::Naive ? total : lowest_gap(*b, placed, alignment);
    placed.push_back(b);
    total = std::max(total, align_up(b->offset + b->size, alignment));
  }
  return total;
}

int64_t memory_lower_bound(const std::vector<MemBlock>& blocks, int64_t alignment) {
  int64_t worst = 0;
  // The peak can only occur when some block becomes alive.
  for (const MemBlock& at : blocks) {
    int64_t alive = 0;
    for (const MemBlock& b : blocks) {
      if (b.first <= at.first && at.first <= b.last) alive += align_up(b.size, alignment);
    }
    worst = std::max(worst, alive);
  }
  return worst;
}

void verify_memory_plan(const std::vector<MemBlock>& blocks) {
  for (size_t i = 0; i < blocks.size(); i++) {
    for (size_t j = i + 1; j < blocks.size(); j++) {
      const MemBlock& a = blocks[i];
      const MemBlock& b = blocks[j];
      bool share_space = a.offset < b.offset + b.size && b.offset < a.offset + a.size;
      check(!(alive_together(a, b) && share_space),
            "memory plan: '" + a.name + "' and '" + b.name + "' overlap");
    }
  }
}

}  // namespace tnpu
