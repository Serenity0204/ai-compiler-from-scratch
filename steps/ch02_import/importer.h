// importer.h - Reads and writes models.
#pragma once

#include <string>

#include "ch02_import/dataset.h"
#include "ch01_graph/graph.h"

namespace tnpu {

// Loads `path` (text, *.tgraph) and its weights (raw little-endian f32, same name with .bin).
// The format is written by export.py and explained in README.md.
Graph load_tgraph(const std::string& path);

// The inverse operation; f32 graphs only.
void save_tgraph(const Graph& g, const std::string& path);

}  // namespace tnpu
