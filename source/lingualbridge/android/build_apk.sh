#!/bin/bash
# build_apk.sh RUNTIME -- build the LingualBridge app (build/LingualBridge.apk, about 3 GB), no Gradle.
# Self-contained: the models and voices are inside; the app copies them out on first start.
#
# RUNTIME is a phone runtime folder as made by ship/build.sh (phone/s2st-qdc): bin/s2st_mono_live, bin/vesp,
# lib/*.so, espeak-ng-data/, model/, voices/. The binaries go into the APK unchanged, as lib/arm64-v8a/libs2st_mono.so,
# libvesp.so and the libraries they need; the app runs them as executables. model/ and voices/ go in as stored
# (uncompressed) assets, espeak-ng-data/ as an asset folder.
#
# Needs: JDK (javac, keytool), Android SDK build-tools (aapt2, d8, zipalign, apksigner) and platform android.jar,
# NDK r30 (llvm-readelf, libc++_shared.so). SDK=... NDK=... override the locations.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); B=$H/build
RT=$(cd "${1:?usage: build_apk.sh RUNTIME (e.g. phone/s2st-qdc)}" && pwd)
OUT_APK=$B/LingualBridge.apk
SDK=${SDK:-${ANDROID_HOME:-$HOME/.android/Sdk}}; [ -d "$SDK" ] || SDK=$HOME/Android/Sdk
NDK=${NDK:-$SDK/ndk/30.0.16248370}
BT=$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)
JAR=$(ls "$SDK"/platforms/*/android.jar | sort -V | tail -1)
LLVM=$NDK/toolchains/llvm/prebuilt/linux-x86_64
for f in "$BT/aapt2" "$BT/d8" "$BT/zipalign" "$BT/apksigner" "$JAR" "$LLVM/bin/llvm-readelf"; do
  [ -e "$f" ] || { echo "missing: $f (set SDK= / NDK=)"; exit 1; }; done
[ -x "$RT/bin/s2st_mono_live" ] && [ -x "$RT/bin/vesp" ] || { echo "$RT: no bin/s2st_mono_live + bin/vesp"; exit 1; }
rm -rf "$B/apk" && mkdir -p "$B/apk/classes" "$B/apk/dex" "$B/apk/root/lib/arm64-v8a"
L=$B/apk/root/lib/arm64-v8a

echo "== native: the translator and vesp as executables, plus the libraries they load"
cp "$RT/bin/s2st_mono_live" "$L/libs2st_mono.so"; cp "$RT/bin/vesp" "$L/libvesp.so"
need() { "$LLVM/bin/llvm-readelf" -d "$1" 2>/dev/null | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p'; }
queue=("$L/libs2st_mono.so")
while [ ${#queue[@]} -gt 0 ]; do
  f=${queue[0]}; queue=("${queue[@]:1}")
  for n in $(need "$f"); do
    [ -e "$L/$n" ] && continue
    if [ -e "$RT/lib/$n" ]; then cp "$RT/lib/$n" "$L/"; queue+=("$L/$n")
    elif [ "$n" = libc++_shared.so ]; then cp "$LLVM/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$L/"
    fi   # anything else is an Android system library (libc, libm, liblog, libaaudio, ...)
  done
done
cp "$RT"/lib/libggml-htp-v*.so "$L/"   # Hexagon DSP code, loaded onto the NPU by FastRPC (not by the linker)
ls "$L" | tr '\n' ' '; echo; du -sh "$L" | cut -f1

echo "== java"
javac -nowarn -Xlint:-options -source 8 -target 8 -bootclasspath "$JAR:$BT/core-lambda-stubs.jar" -d "$B/apk/classes" $(find "$H/src" -name '*.java')
"$BT/d8" --min-api 31 --lib "$JAR" --output "$B/apk/dex" $(find "$B/apk/classes" -name '*.class')

echo "== package (espeak-ng-data as assets: the app unpacks it on first start)"
[ -s "$RT/espeak-ng-data/phontab" ] || { echo "$RT/espeak-ng-data missing"; exit 1; }
mkdir -p "$B/apk/assets" && cp -r "$RT/espeak-ng-data" "$B/apk/assets/"
"$BT/aapt2" link --manifest "$H/AndroidManifest.xml" -I "$JAR" --min-sdk-version 31 --target-sdk-version 35 -A "$B/apk/assets" -o "$B/apk/base.apk"
cp "$B/apk/dex/classes.dex" "$B/apk/root/"
( cd "$B/apk/root" && zip -q -r "$B/apk/base.apk" classes.dex lib )
# the models, stored (not compressed): the app streams them out; gguf/onnx barely compress anyway
{
  mkdir -p "$B/apk/root/assets/models/model" "$B/apk/root/assets/models/voices"
  for f in qwen3-asr-1.7b-4lang-r7-q4km.gguf mmproj-q8_0.gguf hy-mt2-1.8b-q6_k.gguf silero_vad.onnx; do
    ln -f "$RT/model/$f" "$B/apk/root/assets/models/model/$f" 2>/dev/null || cp "$RT/model/$f" "$B/apk/root/assets/models/model/"; done
  for v in en_US-ryan-medium vi_VN-csa-voice-piper-v3-medium zh_CN-huayan-medium piper_ko_female_v1; do for e in onnx onnx.json; do
    ln -f "$RT/voices/$v.$e" "$B/apk/root/assets/models/voices/$v.$e" 2>/dev/null || cp "$RT/voices/$v.$e" "$B/apk/root/assets/models/voices/"; done; done
  ( cd "$B/apk/root" && zip -q -0 -r "$B/apk/base.apk" assets/models )
}
"$BT/zipalign" -p -f 4 "$B/apk/base.apk" "$B/apk/aligned.apk"
KS=$B/signing.keystore   # a local key; keep it to install updates over this build
[ -f "$KS" ] || keytool -genkeypair -keystore "$KS" -storepass lingualbridge -keypass lingualbridge -alias lb \
  -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=LingualBridge" >/dev/null 2>&1
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:lingualbridge --out "$OUT_APK" "$B/apk/aligned.apk"
rm -f "$B/apk/base.apk" "$B/apk/aligned.apk"
echo "built $OUT_APK ($(du -h "$OUT_APK" | cut -f1))"
