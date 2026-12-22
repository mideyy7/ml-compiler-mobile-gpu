#!/usr/bin/env bash
# Measures a model on this Mac and writes results/benchmarks/apple_m1/:
#   <model>_runs.csv   one row per configuration and repeat
#   <model>_ops.csv    one row per dispatch
#
# Usage: scripts/benchmark_laptop.sh MODEL      for example: digit_mlp
#
# The whole set is repeated 3 times, starting from a different configuration
# each time, so that slow drift does not favour one of them.
set -euo pipefail
cd "$(dirname "$0")/.."

model="${1:?usage: scripts/benchmark_laptop.sh MODEL}"
configs=(none fusion memory both)
repeats=3

case "$(pmset -g batt | head -1)" in
  *"AC Power"*) power=mains ;;
  *) power=battery ;;
esac
if pmset -g | grep -q 'lowpowermode *1'; then power="${power}_low_power_mode"; fi
[[ "$power" == mains ]] || echo "Note: measuring on $power. Absolute times will be slower."

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cmake -S . -B build >/dev/null
cmake --build build -j --target mlc mlc_bench >/dev/null
for config in "${configs[@]}"; do
  case "$config" in
    none) passes=() ;;
    fusion) passes=(--fusion) ;;
    memory) passes=(--memory) ;;
    both) passes=(--fusion --memory) ;;
  esac
  ./build/compiler/mlc compile "models/$model" "$work/$config" ${passes[@]+"${passes[@]}"}
done

bench() {  # bench CONFIG REPEAT FILE_PREFIX
  ./build/runtime/mlc_bench "$work/$1" --config "$1" --repeat "$2" --power "$power" \
    --os "macOS $(sw_vers -productVersion)" --csv "$3runs.csv" --ops-csv "$3ops.csv"
}

# The first process after a pause runs with a slower GPU clock. Throw it away.
bench "${configs[0]}" 0 "$work/cold_" >/dev/null
for ((repeat = 1; repeat <= repeats; ++repeat)); do
  for ((i = 0; i < ${#configs[@]}; ++i)); do
    bench "${configs[$(((i + repeat - 1) % ${#configs[@]}))]}" "$repeat" "$work/result_"
  done
done

# Replace the old results only once everything has worked.
out=results/benchmarks/apple_m1
mkdir -p "$out"
mv "$work/result_runs.csv" "$out/${model}_runs.csv"
mv "$work/result_ops.csv" "$out/${model}_ops.csv"
echo "Saved $out/${model}_runs.csv and ${model}_ops.csv"
