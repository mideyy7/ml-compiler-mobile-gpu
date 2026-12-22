#!/usr/bin/env bash
# Runs the random operation and random graph tests on a connected Android
# device's GPU. Usage: scripts/device_tests.sh [-s SERIAL]
set -euo pipefail
cd "$(dirname "$0")/.."

adb=(adb)
while getopts "s:" option; do
  case "$option" in
    s) adb=(adb -s "$OPTARG") ;;
    *) exit 2 ;;
  esac
done

source scripts/device_common.sh
prepare_device
cmake -S . -B build >/dev/null
cmake --build build -j --target mlc >/dev/null
MLC_DEVICE="$("${adb[@]}" get-serialno)" MLC_RUN="$PWD/build-android-$abi/runtime/mlc_run" \
  python3 -m pytest -q -p no:cacheprovider --durations=3 \
  tests/python/test_operations.py tests/python/test_random_graphs.py
