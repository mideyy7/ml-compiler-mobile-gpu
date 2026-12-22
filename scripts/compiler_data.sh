#!/usr/bin/env bash
# Writes the compiler's view of Gemma to results/compiler/, for notebook 02:
# its operations before and after fusion, and where every tensor lives in memory.
# Run scripts/gemma_laptop.sh once before this, which exports the model.
set -euo pipefail
cd "$(dirname "$0")/.."

model=bundles/gemma/model
out=results/compiler
cmake -S . -B build >/dev/null
cmake --build build -j --target mlc >/dev/null
mkdir -p "$out"
# Weights are left out of the lists. There are hundreds, and no pass changes them.
./build/compiler/mlc print "$model" | grep -v ' = weight ' >"$out/gemma_operations_none.txt"
./build/compiler/mlc print "$model" --fusion | grep -v ' = weight ' >"$out/gemma_operations_fusion.txt"
./build/compiler/mlc layout "$model" >"$out/gemma_layout_none.csv"
./build/compiler/mlc layout "$model" --fusion --memory >"$out/gemma_layout_both.csv"
