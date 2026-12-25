// importer.h - Reads and writes models.
#pragma once

#include <string>

#include "tnpu/dataset.h"
#include "tnpu/graph.h"

namespace tnpu {

// Loads `path` (text, *.tgraph) and its weights (raw little-endian f32, same name with .bin).
// The format is written by tools/export.py and explained in docs/ch02.
Graph load_tgraph(const std::string& path);

// The inverse operation; f32 graphs only.
void save_tgraph(const Graph& g, const std::string& path);

}  // namespace tnpu
