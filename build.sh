#!/bin/bash
# build.sh -- build the phone runtime (phone/) from source/ and models/. Nothing prebuilt is shipped;
# the only download is ONNX Runtime's official Android release, checked against a fixed sha256.
#
# Needs (Linux x86_64):
#   Android NDK r30 (30.0.16248370)       NDK=...              (default ~/Android/Sdk/ndk/30.0.16248370)
#   Qualcomm Hexagon SDK 6.6.0.0          HEXAGON_SDK_ROOT=... (default /opt/hexagon/Hexagon_SDK/6.6.0.0)
#     with Hexagon tools 19.0.07          HEXAGON_TOOLS_ROOT=... (default $HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07)
#   cmake >= 3.22, make, a host C/C++ compiler, curl, unzip
#   the phone's OpenCL loader: OPENCL_LIB=path/to/libOpenCL.so, or a phone on adb (pulled from /vendor/lib64)
#   optional, for the button-box firmware: riscv64-unknown-elf gcc + picolibc (see source/lingualbridge/esp32/README.md)
#   optional, for the app: a JDK and the Android SDK (build-tools 36+, a platform android.jar), SDK=...
# Output: phone/s2st-qdc (rooted phones: ./install.sh), phone/LingualBridge.apk (any phone, models inside, about
# 3 GB: ./install_apk.sh phone/LingualBridge.apk) and phone/firmware-esp32c3.bin (optional parts only if their
# toolchain is there).
# Work files go to build/; rerunning reuses them (delete build/ for a clean build).
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); S=$H/source; B=$H/build; OUT=$H/phone
NDK=${NDK:-${ANDROID_NDK_ROOT:-$HOME/Android/Sdk/ndk/30.0.16248370}}
[ -d "$NDK" ] || NDK=$HOME/.android/Sdk/ndk/30.0.16248370
HEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT:-/opt/hexagon/Hexagon_SDK/6.6.0.0}
HEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT:-$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07}
JOBS=${JOBS:-$(nproc)}
ORT_VER=1.22.0
ORT_AAR_SHA=04a4617a9c797cf49225595e45b5546081cb34c86ac817581141577d3b7dbfe2
ORT_LIB_SHA=999ecfdb5b5a13e4   # first 16 hex of libonnxruntime.so (arm64) inside that AAR
TC=$NDK/build/cmake/android.toolchain.cmake
say() { printf '\n== %s\n' "$*"; }
for d in "$NDK" "$HEXAGON_SDK_ROOT" "$HEXAGON_TOOLS_ROOT"; do [ -d "$d" ] || { echo "missing: $d (see the header of build.sh)"; exit 1; }; done
mkdir -p "$B"

say "1/8 OpenCL loader (the phone's own; linked against, and shipped next to the binary)"
mkdir -p "$B/opencl"
if [ -n "${OPENCL_LIB:-}" ]; then cp "$OPENCL_LIB" "$B/opencl/libOpenCL.so"
elif [ ! -s "$B/opencl/libOpenCL.so" ]; then adb pull /vendor/lib64/libOpenCL.so "$B/opencl/libOpenCL.so"; fi
ls -la "$B/opencl/libOpenCL.so"

say "2/8 llama.cpp (CPU + OpenCL/Adreno + Hexagon HTP), source/third_party/llama.cpp"
cmake -S "$S/third_party/llama.cpp" -B "$B/llama" -DCMAKE_TOOLCHAIN_FILE=$TC -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF \
  -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON \
  -DOpenCL_INCLUDE_DIR="$S/third_party/opencl-headers" -DOpenCL_LIBRARY="$B/opencl/libOpenCL.so" \
  -DGGML_HEXAGON=ON -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" -DPREBUILT_LIB_DIR=android_aarch64 \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF >/dev/null
cmake --build "$B/llama" -j "$JOBS" --target llama mtmd ggml-cpu ggml-opencl ggml-hexagon htp-v73 htp-v75 htp-v79 htp-v81 2>&1 | grep -E "error|Built target (llama|mtmd|ggml)" || true
for f in libllama.so libmtmd.so libggml.so libggml-base.so libggml-cpu.so libggml-opencl.so libggml-hexagon.so; do [ -s "$B/llama/bin/$f" ] || { echo "llama.cpp build failed: $f"; exit 1; }; done
ls "$B/llama/ggml/src/ggml-hexagon/"libggml-htp-v*.so >/dev/null || { echo "Hexagon HTP skels not built"; exit 1; }

say "3/8 espeak-ng 1.52.0: Android library, and the voice data (compiled by a host build)"
SONIC="-DFETCHCONTENT_SOURCE_DIR_SONIC-GIT=$S/third_party/sonic -DFETCHCONTENT_FULLY_DISCONNECTED=ON"
cmake -S "$S/third_party/espeak-ng-1.52.0" -B "$B/espeak-android" -DCMAKE_TOOLCHAIN_FILE=$TC -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DUSE_MBROLA=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_LIBSONIC=ON $SONIC >/dev/null
cmake --build "$B/espeak-android" -j "$JOBS" --target espeak-ng >/dev/null
cmake -S "$S/third_party/espeak-ng-1.52.0" -B "$B/espeak-host" -DCMAKE_BUILD_TYPE=Release -DUSE_MBROLA=OFF -DUSE_LIBPCAUDIO=OFF -DUSE_LIBSONIC=ON $SONIC >/dev/null
cmake --build "$B/espeak-host" -j "$JOBS" >/dev/null   # the default target compiles espeak-ng-data
ESPEAK_SO=$(find "$B/espeak-android" -name libespeak-ng.so | head -1); ESPEAK_DATA=$B/espeak-host/espeak-ng-data
[ -s "$ESPEAK_SO" ] && [ -s "$ESPEAK_DATA/phontab" ] && [ -s "$ESPEAK_DATA/vi_dict" ] || { echo "espeak-ng build failed"; exit 1; }

say "4/8 ONNX Runtime $ORT_VER (official Android release from Maven Central, sha256-checked)"
AAR=$B/onnxruntime-android-$ORT_VER.aar
[ -s "$AAR" ] || curl -fL -o "$AAR" https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ORT_VER/onnxruntime-android-$ORT_VER.aar
[ "$(sha256sum "$AAR" | cut -d' ' -f1)" = "$ORT_AAR_SHA" ] || { echo "ONNX Runtime AAR sha256 mismatch"; exit 1; }
rm -rf "$B/ort"; unzip -q -o "$AAR" "jni/arm64-v8a/libonnxruntime.so" "headers/*" -d "$B/ort"
[ "$(sha256sum "$B/ort/jni/arm64-v8a/libonnxruntime.so" | cut -c1-16)" = "$ORT_LIB_SHA" ] || { echo "libonnxruntime.so mismatch"; exit 1; }

say "5/8 the translator (s2st_mono), source/lingualbridge/harness/src"
L=$S/third_party/llama.cpp; M=$S/lingualbridge/harness/src
mkdir -p "$B/mono"
$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang++ -std=c++17 -O2 -DS2ST_WITH_ESPEAK \
  $M/mono.cc $M/tts.cc $M/vad.cc $M/silero.cc $M/http.cc \
  -I$M -I$L/include -I$L/ggml/include -I$L/tools/mtmd -I"$B/ort/headers" -I$S/third_party/espeak-ng-1.52.0/src/include \
  -L"$B/llama/bin" -lllama -lmtmd -lggml -lggml-base "$B/ort/jni/arm64-v8a/libonnxruntime.so" "$ESPEAK_SO" \
  -laaudio -o "$B/mono/s2st_mono"
$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang -O2 -Wall \
  $M/vesp.c -o "$B/mono/vesp"   # virtual button box (ESP_DEV=virtual in translator.conf)

say "6/8 assemble phone/s2st-qdc"
P=$OUT/s2st-qdc; rm -rf "$OUT"; mkdir -p "$P"/{bin,lib,model,voices} "$OUT/boot"
cp "$B/mono/s2st_mono" "$P/bin/s2st_mono_live"; cp "$B/mono/vesp" "$P/bin/vesp"
cp "$B/llama/bin/"{libllama,libmtmd,libggml,libggml-base,libggml-cpu,libggml-opencl,libggml-hexagon}.so "$P/lib/"
cp "$B/llama/ggml/src/ggml-hexagon/"libggml-htp-v*.so "$P/lib/"   # DSP skels (v79 = Snapdragon 8 Elite)
cp "$B/ort/jni/arm64-v8a/libonnxruntime.so" "$ESPEAK_SO" "$B/opencl/libOpenCL.so" "$P/lib/"
cp "$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$P/lib/"
cp -r "$ESPEAK_DATA" "$P/espeak-ng-data"
cp "$H"/models/asr/* "$H"/models/mt/* "$H"/models/vad/* "$P/model/"
cp "$H"/models/tts/* "$P/voices/"
R=$S/lingualbridge/harness/scripts
cp "$R/root/translator_boot.sh" "$R/ship/translator.conf" "$R/ship/run_live.sh" "$P/"
cp "$R/ship/translator_hook.sh" "$OUT/boot/translator.sh"
echo 15 > "$P/volume.txt"
chmod 755 "$P/bin/s2st_mono_live" "$P/bin/vesp" "$P/translator_boot.sh" "$P/run_live.sh" "$OUT/boot/translator.sh"

say "7/8 button-box firmware (optional)"
if command -v riscv64-unknown-elf-gcc >/dev/null; then
  rm -rf "$B/esp32"; cp -r "$S/lingualbridge/esp32" "$B/esp32"
  # the Makefile wants esptool (elf2image) in esp32/.venv; use one on PATH, else make that venv (esptool 5.6.0)
  if command -v esptool >/dev/null; then ESPTOOL=$(command -v esptool)
  else python3 -m venv "$B/esp32/.venv" && "$B/esp32/.venv/bin/pip" install -q esptool==5.6.0 && ESPTOOL=$B/esp32/.venv/bin/esptool; fi
  make -C "$B/esp32/arduino" release ESPTOOL="$ESPTOOL" >/dev/null && cp "$B/esp32/arduino/main.bin" "$OUT/firmware-esp32c3.bin" \
    && echo "phone/firmware-esp32c3.bin" || echo "firmware build failed (optional; see source/lingualbridge/esp32/README.md)"
else
  echo "skipped: riscv64-unknown-elf-gcc not found"
fi

say "8/8 the app (no root needed): phone/LingualBridge.apk"
SDK=${SDK:-${ANDROID_HOME:-$HOME/Android/Sdk}}; [ -d "$SDK" ] || SDK=$HOME/.android/Sdk
if command -v javac >/dev/null && ls "$SDK"/build-tools/*/aapt2 >/dev/null 2>&1; then
  rm -rf "$B/android"; cp -r "$S/lingualbridge/android" "$B/android"
  SDK=$SDK NDK=$NDK bash "$B/android/build_apk.sh" "$P" | tail -1 && cp "$B/android/build/LingualBridge.apk" "$OUT/"
else
  echo "skipped: needs a JDK and the Android SDK build-tools (SDK=...)"
fi

say "done: $(du -sh "$OUT" | cut -f1) in $OUT -- install with ./install_apk.sh -s SERIAL phone/LingualBridge.apk (or ./install.sh, rooted)"
