#!/usr/bin/env bash
# Builds the runtime for Android into build-android-<abi>/.
# Usage: scripts/build_android.sh [arm64-v8a|armeabi-v7a]
set -euo pipefail
cd "$(dirname "$0")/.."

abi="${1:-arm64-v8a}"
ndk="${ANDROID_NDK_HOME:-/opt/homebrew/share/android-ndk}"
toolchain="$ndk/build/cmake/android.toolchain.cmake"
if [[ ! -f "$toolchain" ]]; then
  echo "Android NDK not found. Set ANDROID_NDK_HOME." >&2
  exit 1
fi

# The C++ library is linked statically, so one file is all a device needs.
cmake -S . -B "build-android-$abi" \
  -DCMAKE_TOOLCHAIN_FILE="$toolchain" \
  -DANDROID_ABI="$abi" \
  -DANDROID_PLATFORM=android-28 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "build-android-$abi" -j
