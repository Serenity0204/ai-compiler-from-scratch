#!/bin/sh
# Optional (chapter 13): graph -> MLIR -> LLVM IR -> native code, then compare the results.
# Needs: apt install mlir-18-tools clang-18      Usage: steps/ch13_mlir/run.sh [mlp|cnn]
set -e
model=${1:-cnn}
v=${LLVM_VERSION:-18}
cd "$(dirname "$0")/../.."
out=build/mlir
mkdir -p $out

./build/tnc models/$model.tgraph -o $out/$model.tnpu --emit-mlir $out/$model.mlir > /dev/null

# 1. Tensors become memory buffers, linalg ops become loops, loops become branches,
#    and finally everything becomes the `llvm` dialect.
mlir-opt-$v $out/$model.mlir \
  --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" \
  --convert-linalg-to-loops \
  --expand-strided-metadata \
  --lower-affine \
  --convert-scf-to-cf \
  --convert-math-to-llvm \
  --convert-arith-to-llvm \
  --convert-cf-to-llvm \
  --finalize-memref-to-llvm \
  --convert-func-to-llvm \
  --reconcile-unrealized-casts \
  -o $out/$model.llvm.mlir

# 2. llvm dialect -> LLVM IR -> object file, linked with our checker.
mlir-translate-$v --mlir-to-llvmir $out/$model.llvm.mlir -o $out/$model.ll
clang++-$v -std=c++17 -O2 -Wno-override-module -Isteps steps/ch13_mlir/check_mlir.cpp $out/$model.ll \
  build/libtnpu_compiler.a build/libtnpu_runtime.a -o $out/check_$model
$out/check_$model models/$model.tgraph
