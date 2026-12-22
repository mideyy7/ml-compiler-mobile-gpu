# Shared by the scripts that use an Android device. Source it, do not run it.
# Expects the working directory to be the repository and `adb` to be an array.

remote=/data/local/tmp/mlc

property() { "${adb[@]}" shell getprop "$1" | tr -d '\r'; }

# Finds the device, builds the runtime for it, and sets model, abi, android and
# slug, the device's name in results/.
prepare_device() {
  if ! "${adb[@]}" get-state >/dev/null; then
    echo "No usable device. Check the cable, USB debugging, and the prompt on its screen." >&2
    exit 1
  fi
  model="$(property ro.product.model)"
  abi="$(property ro.product.cpu.abi)"
  android="$(property ro.build.version.release)"
  slug="$(echo "$model" | tr '[:upper:] ' '[:lower:]_' | tr -cd '[:alnum:]_-')"
  echo "Found $model ($abi), Android $android"

  local build_log
  if ! build_log="$(scripts/build_android.sh "$abi" 2>&1)"; then
    echo "$build_log" >&2
    exit 1
  fi
}
