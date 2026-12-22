#!/usr/bin/env bash
# Compares MatMul tile and workgroup sizes on a connected Android device, and
# writes results/matmul/<device>.csv.
#
# Usage: scripts/matmul_tune.sh [-s SERIAL] [-r REPEATS] [-t "TILING..."] [-p | -u]
#   -t  only these tilings, instead of the full sweep. For slow devices.
#   -p  only prepare the bundles, in bundles/matmul/, without using a device.
#   -u  use those bundles. Preparing takes over a minute, which is a waste of a
#       streamed device.
#
# Everything is prepared before the device is touched.
set -euo pipefail
cd "$(dirname "$0")/.."

adb=(adb)
repeats=2
tilings=()
prepare=1
measure=1
while getopts "s:r:t:pu" option; do
  case "$option" in
    s) adb=(adb -s "$OPTARG") ;;
    r) repeats="$OPTARG" ;;
    t) read -ra tilings <<<"$OPTARG" ;;
    p) measure=0 ;;
    u) prepare=0 ;;
    *) exit 2 ;;
  esac
done
if ((${#tilings[@]} == 0)); then
  for tile in 1x4 1x8 1x16 2x4 2x8 2x16 4x4 4x8 4x16 8x4 8x8; do
    for group in 4x4 8x4 8x8 16x4 4x16 32x2 16x8; do
      tilings+=("$tile@$group")
    done
  done
fi

# Batch x rows x inner x columns. Gemma's own shapes, then squares.
shapes=(
  "1x128x640x2048 bf16" "1x128x2048x640 bf16" "1x128x640x1024 bf16" "1x128x1024x640 bf16"
  "1x128x640x256 bf16" "1x1x640x32768 bf16" "4x128x256x128 f32" "4x128x128x256 f32"
  "1x64x64x64 f32" "1x128x128x128 f32" "1x256x256x256 f32" "1x512x512x512 f32"
  "1x1024x1024x1024 f32"
)

source scripts/device_common.sh
work=bundles/matmul
if ((prepare)); then
  cmake -S . -B build >/dev/null
  cmake --build build -j --target matmul_sweep >/dev/null
  rm -rf "$work"
  mkdir -p "$work/sweep"
  for shape in "${shapes[@]}"; do
    read -r size type <<<"$shape"
    ./build/compiler/matmul_sweep "$work/sweep/$size" "$size" "$type" "${tilings[@]}"
  done
fi
if ((!measure)); then exit 0; fi

prepare_device
cp "build-android-$abi/runtime/matmul_tune" "$work/sweep/"
{
  echo "cd $remote/sweep; chmod 755 matmul_tune; failed=0"
  for ((repeat = 1; repeat <= repeats; ++repeat)); do
    echo "echo 'Repeat $repeat of $repeats'"
    for shape in "${shapes[@]}"; do
      echo "./matmul_tune ${shape% *} --csv sweep.csv --runs 3 --repeat $repeat || failed=1"
    done
  done
  echo "exit \$failed"
} >"$work/sweep/run.sh"
"${adb[@]}" shell "rm -rf $remote/sweep && mkdir -p $remote"
"${adb[@]}" push "$work/sweep" "$remote/" >/dev/null
status=0
"${adb[@]}" shell sh "$remote/sweep/run.sh" || status=$?
mkdir -p results/matmul
"${adb[@]}" pull "$remote/sweep/sweep.csv" "results/matmul/$slug.csv" >/dev/null
"${adb[@]}" shell rm -rf "$remote/sweep"
echo "Saved results/matmul/$slug.csv"
exit "$status"
