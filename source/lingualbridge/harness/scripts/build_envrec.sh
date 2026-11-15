#!/bin/bash
# Build src/envrec.cc (room profiling + speech collection over AAudio) for the phone.
# Needs only the NDK: AAudio is part of Android (API >= 28 for input presets).
set -euo pipefail
B=$(cd "$(dirname "$0")/.." && pwd)
NDK=${NDK:-$HOME/.android/Sdk/ndk/30.0.16248370}
mkdir -p "$B/build-android"
"$NDK"/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++ -std=c++17 -O2 -Wall \
  "$B/src/envrec.cc" -laaudio -o "$B/build-android/envrec"
echo "built $B/build-android/envrec"
