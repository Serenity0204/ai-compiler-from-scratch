// views.h - Values that share memory. Declared here, because views are a kind of memory planning,
// and implemented in backend/views.cpp.
#pragma once

#include "ir/graph.h"

namespace tnpu {

// Lets the results of Slice and the inputs of Concat share the memory of another value, by
// filling in Value::view_of, view_offset and view_stride. Slice and Concat then cost nothing.
void assign_views(Graph& g);

// The value whose memory `value` lives in: itself, unless it is a view.
int owner_of(const Graph& g, int value);

// Implemented in backend/append.cpp: the new part of every Append is computed
// directly into the cache, at a place that depends on the position. Called by assign_views().
void place_appends(Graph& g);

// The largest position at which the new tokens still fit into the caches. 0 without caches.
int max_position(const Graph& g);

}  // namespace tnpu
