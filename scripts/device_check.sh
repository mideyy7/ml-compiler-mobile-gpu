#!/usr/bin/env bash
# Runs the milestone 0 check on a connected Android device and saves the report
# to results/devices/<model>.csv.
#
# Usage: scripts/device_check.sh [-s SERIAL] [-u UPLOAD_MB]
#   -s  which device to use, when more than one is connected (see: adb devices)
#   -u  also time the upload of a dummy file of this many megabytes
set -euo pipefail
cd "$(dirname "$0")/.."

adb=(adb)
upload_mb=0
while getopts "s:u:" option; do
  case "$option" in
    s) adb=(adb -s "$OPTARG") ;;
    u) upload_mb="$OPTARG" ;;
    *) exit 2 ;;
  esac
done

source scripts/device_common.sh
prepare_device

"${adb[@]}" shell mkdir -p "$remote"
"${adb[@]}" push "build-android-$abi/runtime/device_check" "$remote/" >/dev/null
"${adb[@]}" shell chmod 755 "$remote/device_check"
"${adb[@]}" shell rm -f "$remote/report.csv"

status=0
"${adb[@]}" shell "$remote/device_check" --csv "$remote/report.csv" || status=$?

report="results/devices/$slug.csv"
mkdir -p results/devices
"${adb[@]}" pull "$remote/report.csv" "$report" >/dev/null
{
  echo "model,$model"
  echo "abi,$abi"
  echo "soc,$(property ro.board.platform)"
  echo "android_version,$android"
  echo "android_build,$(property ro.build.display.id)"
  echo "security_patch,$(property ro.build.version.security_patch)"
  echo "ram_kb,$("${adb[@]}" shell cat /proc/meminfo | awk '/MemTotal/ {print $2}')"
} >>"$report"

if ((upload_mb > 0)); then
  # Random bytes, so that adb cannot make the transfer look faster by compressing.
  dummy="$(mktemp)"
  trap 'rm -f "$dummy"' EXIT
  head -c "$((upload_mb * 1024 * 1024))" /dev/urandom >"$dummy"
  start="$(date +%s)"
  "${adb[@]}" push "$dummy" "$remote/dummy" >/dev/null
  seconds="$(($(date +%s) - start))"
  "${adb[@]}" shell rm -f "$remote/dummy"
  echo "Uploaded $upload_mb MB in $seconds s"
  printf 'upload_mb,%s\nupload_seconds,%s\n' "$upload_mb" "$seconds" >>"$report"
fi

echo "Saved $report"
exit "$status"
