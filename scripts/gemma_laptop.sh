#!/usr/bin/env bash
# The milestone 8 check: Gemma 3 270M on this computer's GPU.
#
#   - final scores within the limits, with every combination of compiler passes
#   - generated tokens identical to Hugging Face's, with no passes and with both
#
# Needs `torch`, `transformers` and access to the model on Hugging Face. The
# weights stay in bundles/, which is never committed.
set -euo pipefail
cd "$(dirname "$0")/.."

reference=models/gemma_3_270m/reference.json
work=bundles/gemma
cmake -S . -B build >/dev/null
cmake --build build -j >/dev/null
if [[ ! -f "$work/model/expected.bin" ]]; then
  PYTHONPATH=python python3 -m mlc_export.gemma_export "$reference" "$work/model"
fi

# One at a time and deleted afterwards, because each is over 500 MB.
trap 'rm -rf "$work/check"' EXIT
for config in none fusion memory both; do
  case "$config" in
    none) passes=() ;;
    fusion) passes=(--fusion) ;;
    memory) passes=(--memory) ;;
    both) passes=(--fusion --memory) ;;
  esac
  echo "== $config"
  ./build/compiler/mlc compile "$work/model" "$work/check" ${passes[@]+"${passes[@]}"}
  ./build/runtime/mlc_run "$work/check" "$work/model/inputs.bin" "$work/model/expected.bin" \
    --gemma-scores
  if [[ "$config" == none || "$config" == both ]]; then
    ./build/runtime/gemma_generate "$work/check" "$reference" | tail -1
  fi
done
