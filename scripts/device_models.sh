#!/usr/bin/env bash
# Checks models against PyTorch on a connected Android device, with every
# combination of compiler passes. With -b it then measures them and writes
# results/benchmarks/<device>/<model>_runs.csv and <model>_ops.csv.
#
# Usage: scripts/device_models.sh [-s SERIAL] [-b] MODEL...    e.g. digit_vit
#
# Everything is compiled and packed before the device is touched, then sent and
# run in one go, because time on a streamed device is limited.
set -euo pipefail
cd "$(dirname "$0")/.."

adb=(adb)
bench=0
while getopts "s:b" option; do
  case "$option" in
    s) adb=(adb -s "$OPTARG") ;;
    b) bench=1 ;;
    *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))
if (($# == 0)); then
  echo "usage: scripts/device_models.sh [-s SERIAL] [-b] MODEL..." >&2
  exit 2
fi

source scripts/device_common.sh
prepare_device
cmake -S . -B build >/dev/null
cmake --build build -j --target mlc >/dev/null

configs=(none fusion memory both)
repeats=3
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/models"
cp "build-android-$abi/runtime/mlc_run" "build-android-$abi/runtime/mlc_bench" "$work/models/"
for name in "$@"; do
  for config in "${configs[@]}"; do
    case "$config" in
      none) passes=() ;;
      fusion) passes=(--fusion) ;;
      memory) passes=(--memory) ;;
      both) passes=(--fusion --memory) ;;
    esac
    ./build/compiler/mlc compile "models/$name" "$work/models/$name/$config" \
      ${passes[@]+"${passes[@]}"} >/dev/null
  done
  cp "models/$name/inputs.bin" "models/$name/expected.bin" "$work/models/$name/"
done

# The commands for the device. Checks stop at the first wrong answer, so nothing
# is measured unless every configuration is correct.
{
  echo "set -e"
  echo "cd $remote/models"
  echo "chmod 755 mlc_run mlc_bench"
  for name in "$@"; do
    for config in "${configs[@]}"; do
      echo "echo '$config:'"
      echo "./mlc_run $name/$config $name/inputs.bin $name/expected.bin"
    done
  done
  if ((bench)); then
    power=battery
    if "${adb[@]}" shell dumpsys battery | grep -q 'powered: true'; then power=mains; fi
    echo "temperature() { dumpsys battery | grep temperature; }"
    for name in "$@"; do
      run="--os 'Android $android' --power $power"
      echo "temperature"
      # The first process after a pause runs with a slower GPU clock. Throw it away.
      echo "./mlc_bench $name/none --config none --repeat 0 $run --csv cold --ops-csv cold_ops >/dev/null"
      for ((repeat = 1; repeat <= repeats; ++repeat)); do
        for ((i = 0; i < ${#configs[@]}; ++i)); do
          config="${configs[$(((i + repeat - 1) % ${#configs[@]}))]}"
          echo "./mlc_bench $name/$config --config $config --repeat $repeat $run" \
            "--csv ${name}_runs.csv --ops-csv ${name}_ops.csv"
        done
      done
      echo "temperature"
    done
  fi
} >"$work/models/run.sh"

"${adb[@]}" shell "rm -rf $remote/models && mkdir -p $remote"
"${adb[@]}" push "$work/models" "$remote/" >/dev/null
"${adb[@]}" shell sh "$remote/models/run.sh"

if ((bench)); then
  out="results/benchmarks/$slug"
  mkdir -p "$out"
  for name in "$@"; do
    for kind in runs ops; do
      "${adb[@]}" pull "$remote/models/${name}_$kind.csv" "$work/" >/dev/null
      mv "$work/${name}_$kind.csv" "$out/"
    done
  done
  echo "Saved $out"
fi
"${adb[@]}" shell rm -rf "$remote/models"
