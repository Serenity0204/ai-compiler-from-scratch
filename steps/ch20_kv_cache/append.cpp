// Append, the operator behind the KV cache. The interpreter copies the whole cache; on the
// accelerator the new part is computed directly into its place, so an Append costs nothing.
#include <algorithm>
#include <cstring>

#include "ch03_interpreter/interpreter.h"
#include "ch08_memory/views.h"

namespace tnpu {

Tensor eval_append_node(const Graph& g, const Node& n, const std::vector<const Tensor*>& in) {
  Tensor out = *in[0];
  const Tensor& part = *in[1];
  int axis = n.attrs.axis, rows = part.shape[1], width = part.shape[2], cache_width = out.shape[2];
  check(g.position >= 0 && g.position + part.shape[axis] <= out.shape[axis], n.name + ": the cache is full");
  for (int r = 0; r < rows; r++) {
    int64_t from = int64_t{r} * width;
    int64_t to = axis == 1 ? int64_t{g.position + r} * cache_width : int64_t{r} * cache_width + g.position;
    if (out.dtype == DType::F32) std::copy_n(&part.f32[from], width, &out.f32[to]);
    else std::copy_n(&part.i8[from], width, &out.i8[to]);
  }
  return out;
}

void place_appends(Graph& g) {
  for (const Node& n : g.nodes) {
    if (n.op != OpKind::Append) continue;
    int cache = n.inputs[0], part = n.inputs[1];
    int producer = g.producer_of(part);
    std::string who = n.name + ": ";
    check(g.is_cache(cache) && g.has_single_use(cache), who + "the old cache must not be used by anybody else");
    check(producer >= 0 && g.nodes[producer].op != OpKind::Slice && g.nodes[producer].op != OpKind::Concat &&
              g.nodes[producer].op != OpKind::Quantize && g.values[part].view_of < 0,
          who + "the new part cannot be computed directly into the cache");
    int width = g.values[cache].shape[2];
    g.values[n.output].view_of = cache;  // the whole cache, in its place
    g.values[part].view_of = cache;
    g.values[part].view_stride = width;
    g.values[part].view_step = n.attrs.axis == 1 ? width : 1;  // the next row, or the next column
  }
}

int max_position(const Graph& g) {
  int room = -1;
  for (const Node& n : g.nodes) {
    if (n.op != OpKind::Append) continue;
    int left = g.values[n.inputs[0]].shape[n.attrs.axis] - g.values[n.inputs[1]].shape[n.attrs.axis];
    room = room < 0 ? left : std::min(room, left);
  }
  return std::max(room, 0);
}

}  // namespace tnpu
