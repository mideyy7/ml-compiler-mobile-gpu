#!/usr/bin/env bash
# Everything milestone 10 needs from a streamed phone, in one session: tunes
# MatMul, picks the best tiling, then checks and measures Gemma with it.
#
# Usage: scripts/matmul_tune.sh -p, before the session starts, and then
#        scripts/pixel_session.sh SERIAL
set -euo pipefail
cd "$(dirname "$0")/.."
serial="$1"
adb=(adb -s "$serial")
source scripts/device_common.sh
prepare_device
# A wrong tiling is reported, and is no reason to stop: it will not be picked.
scripts/matmul_tune.sh -u -s "$serial" || true
best="$(scripts/best_tiling.py "results/matmul/$slug.csv")"
echo "Best tiling for Gemma on $model: $best"
scripts/gemma_device.sh -s "$serial" -m "$best"
