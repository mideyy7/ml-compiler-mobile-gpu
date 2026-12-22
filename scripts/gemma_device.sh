#!/usr/bin/env bash
# Checks and measures Gemma 3 270M on a connected Android device.
#
# Usage: scripts/gemma_device.sh [-s SERIAL] [-q] [-m TILING]
#   -q  quick: one prompt, one score check and two runs per timing, with no
#       passes and with both. For rehearsing on a slow device.
#   -m  compares no passes, both passes, and both passes with every MatMul tiled,
#       and generates the text with the last. TILING is for example 4x8@8x4.
#
# Written for streamed devices, where minutes are limited. Compiling happens
# before the device is touched, the weights are sent once, the most important
# checks come first, and results are saved after every stage.
# Run scripts/gemma_laptop.sh once before this, which exports the model.
set -euo pipefail
cd "$(dirname "$0")/.."

adb=(adb)
quick=0
tiling=
while getopts "s:qm:" option; do
  case "$option" in
    s) adb=(adb -s "$OPTARG") ;;
    q) quick=1 ;;
    m) tiling="$OPTARG" ;;
    *) exit 2 ;;
  esac
done
if ((quick)); then
  configs=(none both) repeats=1 warmup=0 runs=1 samples=1 prompts=1
else
  configs=(none fusion memory both) repeats=3 warmup=3 runs=20 samples=10 prompts=10
fi
best=both
if [[ -n "$tiling" ]]; then
  best="both+$tiling"
  configs=(none both "$best")
fi

exported=bundles/gemma/model
if [[ ! -f "$exported/expected.bin" ]]; then
  echo "Run scripts/gemma_laptop.sh first." >&2
  exit 1
fi
source scripts/device_common.sh
cmake -S . -B build >/dev/null
cmake --build build -j --target mlc >/dev/null

work=bundles/gemma/device
rm -rf "$work"
mkdir -p "$work/send"
trap 'rm -rf "$work"' EXIT
for config in "${configs[@]}"; do
  case "$config" in
    none) passes=() ;;
    fusion) passes=(--fusion) ;;
    memory) passes=(--memory) ;;
    both) passes=(--fusion --memory) ;;
    *) passes=(--fusion --memory --matmul "$tiling") ;;
  esac
  ./build/compiler/mlc compile "$exported" "$work/send/$config" ${passes[@]+"${passes[@]}"}
  # The passes do not change the weights, so one copy serves every configuration.
  if [[ -f "$work/weights.bin" ]]; then
    cmp "$work/weights.bin" "$work/send/$config/weights.bin"
    rm "$work/send/$config/weights.bin"
  else
    mv "$work/send/$config/weights.bin" "$work/weights.bin"
  fi
done
# One sample is [128, 640] embeddings and [128] select in, 262144 scores out.
head -c $((samples * (128 * 640 + 128) * 4)) "$exported/inputs.bin" >"$work/send/inputs.bin"
head -c $((samples * 262144 * 4)) "$exported/expected.bin" >"$work/send/expected.bin"
cp models/gemma_3_270m/reference.json "$work/send/"

SECONDS=0
stage() { echo "[$((SECONDS / 60))m$((SECONDS % 60))s] $*"; }
prepare_device
cp "build-android-$abi/runtime/"{mlc_run,mlc_bench,gemma_generate} "$work/send/"
power=battery
if "${adb[@]}" shell dumpsys battery | grep -q 'powered: true'; then power=mains; fi
remote="$remote/gemma"
temperature() { "${adb[@]}" shell dumpsys battery | awk '/temperature/ {print $2 / 10 " C"}'; }

stage "Sending the weights"
"${adb[@]}" shell "rm -rf $remote && mkdir -p $remote"
"${adb[@]}" push "$work/weights.bin" "$remote/weights.bin" >/dev/null
"${adb[@]}" push "$work/send/." "$remote/" >/dev/null
links="$(for config in "${configs[@]}"; do echo "ln -s ../weights.bin $config/weights.bin;"; done)"
"${adb[@]}" shell "cd $remote && chmod 755 mlc_run mlc_bench gemma_generate && $links"

out="results/benchmarks/$slug"
name=gemma_3_270m
if [[ -n "$tiling" ]]; then name+=_tiled; fi
if ((quick)); then name+=_quick; fi
mkdir -p "$out"

stage "Generating text"
"${adb[@]}" shell "cd $remote && ./gemma_generate $best reference.json --prompts $prompts" |
  tee "$work/checks.txt"
cp "$work/checks.txt" "$out/${name}_checks.txt"

for config in "${configs[@]}"; do
  stage "Checking scores: $config"
  echo "$config:" >>"$work/checks.txt"
  "${adb[@]}" shell "cd $remote && ./mlc_run $config inputs.bin expected.bin --gemma-scores \
    --save scores.bin" | tee -a "$work/checks.txt"
done
cp "$work/checks.txt" "$out/${name}_checks.txt"
# The scores of the last configuration, to see how the errors are spread.
"${adb[@]}" pull "$remote/scores.bin" "$work/scores.bin" >/dev/null
scripts/error_histogram.py "$work/scores.bin" "$work/send/expected.bin" >"$out/${name}_errors.csv"

for ((repeat = 1; repeat <= repeats; ++repeat)); do
  stage "Timing, repeat $repeat of $repeats, battery at $(temperature)"
  for ((i = 0; i < ${#configs[@]}; ++i)); do
    config="${configs[$(((i + repeat - 1) % ${#configs[@]}))]}"
    "${adb[@]}" shell "cd $remote && ./mlc_bench $config --config $config --repeat $repeat \
      --warmup $warmup --runs $runs --os 'Android $android' --power $power \
      --csv runs.csv --ops-csv ops.csv"
  done
  for kind in runs ops; do
    "${adb[@]}" pull "$remote/$kind.csv" "$work/$kind.csv" >/dev/null
    mv "$work/$kind.csv" "$out/${name}_$kind.csv"
  done
done
stage "Done, battery at $(temperature). Saved $out/${name}_*"
"${adb[@]}" shell rm -rf "$remote"
