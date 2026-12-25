// mlir_export.h - Prints an optimized f32 graph as MLIR (func, tensor, linalg, arith, math).
#pragma once

#include <string>

#include "ch01_graph/graph.h"

namespace tnpu {

// The graph must have been through optimize_graph(): NHWC layout, no BatchNorm.
// The result is a module with one function:  @model(tensor<...>) -> tensor<...>
// With elide_weights the constants are replaced by zeros, to get something short to read.
std::string export_mlir(const Graph& g, bool elide_weights = false);

}  // namespace tnpu
