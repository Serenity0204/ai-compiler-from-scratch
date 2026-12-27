#!/bin/sh
# Runs the programs built from steps/ and from project/ and compares every byte that they write.
#   sh tools/compare_project.sh build project/build
set -eu
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
cd "$(dirname "$0")/.."

run() {  # run <folder of the programs> <folder for the results>
  mkdir -p "$2"
  for model in mlp cnn; do
    "$1/tnc" models/$model.tgraph -o "$2/$model.tnpu" --dump-graph --dump-asm --emit-mlir "$2/$model.mlir" --emit-svg "$2/$model" > "$2/$model.txt"
    "$1/tnc" models/$model.tgraph -o "$2/$model-slow.tnpu" --no-fuse --no-double-buffer --mem naive --sched serial > "$2/$model-slow.txt"
    "$1/tnrun" "$2/$model.tnpu" --show 200 --profile > "$2/$model-run.txt"
  done
  "$1/tngpt" --tokens 200 --profile "ROMEO:" | grep -v "this computer" > "$2/gpt.txt"
  if [ -f models/gpt2/gpt2.tgpt ]; then
    "$1/tngpt" --model gpt2 --profile "The capital of France is" | grep -v "this computer" > "$2/gpt2.txt"
  fi
  sed -i "s|$2/||g" "$2"/*.txt
}
run "$1" "$out/steps"
run "$2" "$out/project"
diff -r "$out/steps" "$out/project"
echo "steps/ and project/ give the same $(ls "$out/steps" | wc -l) files"
