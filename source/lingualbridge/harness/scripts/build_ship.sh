#!/bin/bash
# build_ship.sh -- assemble the hand-over package in AI-Translator/dist/ship: models + source, no built binaries.
# The judge runs ship/build.sh to produce phone/, then ship/install.sh.
#
#   SERIAL=a9f1cc8 bash harness/scripts/build_ship.sh
#
# models/   pulled from the phone (the exact deployed files, sha256-checked against the phone)
# source/   lingualbridge (this repo's tracked files + uncommitted changes), third_party (llama.cpp at the
#           commit the deployed libs were built from, espeak-ng 1.52.0, sonic, Khronos OpenCL headers)
# README.md, LICENSES.md, models/README.md come from harness/scripts/ship/docs/.
# dist/repo: the same minus the model files, for a git repository (no file over 100 MB), with its .gitignore.
# The app, LingualBridge.apk (about 3 GB, models inside), goes NEXT TO ship/ (dist/LingualBridge.apk), not in it:
# inside it would carry the models twice. build.sh rebuilds it from ship/.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)            # LingualBridge
TOP=$(cd "$REPO/.." && pwd)                           # AI-Translator
SHIP=${SHIP:-$TOP/dist/ship}
SERIAL=${SERIAL:-a9f1cc8}
DEV=/data/local/tmp/s2st-qdc
LLAMA=${LLAMA:-$TOP/third_party/llama.cpp}; LLAMA_COMMIT=25747b08e   # what build-android-hex (= the phone's lib/) was built from
ESPEAK=${ESPEAK:-$TOP/third_party/espeak-ng-1.52.0}
A="adb -s $SERIAL"
say() { printf '  %s\n' "$*"; }

pull() {   # pull DEVICE_PATH LOCAL_PATH, skip if the local copy already has the device's sha256
  local want; want=$($A shell sha256sum "$1" | cut -d' ' -f1)
  if [ -f "$2" ] && [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$want" ]; then return 0; fi
  mkdir -p "$(dirname "$2")"; $A pull "$1" "$2" >/dev/null
  [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$want" ] || { echo "sha mismatch after pull: $1"; exit 1; }
}
$A get-state >/dev/null || { echo "device $SERIAL not connected"; exit 1; }
mkdir -p "$SHIP"
# keep models/ (sha-checked by pull); everything else is rebuilt
find "$SHIP" -mindepth 1 -maxdepth 1 ! -name models -exec rm -rf {} +

echo "[1/4] models (pulled from $SERIAL:$DEV, as deployed)"
M=$SHIP/models
pull $DEV/model/qwen3-asr-1.7b-4lang-r7-q4km.gguf "$M/asr/qwen3-asr-1.7b-4lang-r7-q4km.gguf"
pull $DEV/model/mmproj-q8_0.gguf "$M/asr/mmproj-q8_0.gguf"
pull $DEV/model/hy-mt2-1.8b-q6_k.gguf "$M/mt/hy-mt2-1.8b-q6_k.gguf"
pull $DEV/model/silero_vad.onnx "$M/vad/silero_vad.onnx"
for v in en_US-ryan-medium vi_VN-csa-voice-piper-v3-medium zh_CN-huayan-medium piper_ko_female_v1; do   # mono.cc defaults
  pull $DEV/voices/$v.onnx "$M/tts/$v.onnx"; pull $DEV/voices/$v.onnx.json "$M/tts/$v.onnx.json"; done
say "$(find "$M" -type f | wc -l) files, $(du -sh "$M" | cut -f1)"

echo "[2/4] source/lingualbridge (tracked files + working-tree changes)"
LB=$SHIP/source/lingualbridge
{ git -C "$REPO" ls-files harness esp32 docs patches android README.md
  git -C "$REPO" ls-files --others --exclude-standard docs/eval harness/scripts; } | sort -u \
  | grep -v -E '^(harness/third_party/|docs/vi-corpus-candidates.md)' \
  | while read f; do [ -f "$REPO/$f" ] && { mkdir -p "$LB/$(dirname "$f")"; cp "$REPO/$f" "$LB/$f"; }; done
changes=$(git -C "$REPO" status --short harness esp32 docs patches android | grep -v vi-corpus || true)
if [ -z "$changes" ]; then echo "LingualBridge $(git -C "$REPO" rev-parse HEAD) (clean)" > "$LB/VERSION.txt"
else { echo "LingualBridge $(git -C "$REPO" rev-parse --short HEAD), plus these working-tree changes (the deployed build includes them):"
       echo "$changes"; } > "$LB/VERSION.txt"; fi
# no built binaries in source/
bins=$(find "$LB" -type f -exec file {} + | grep -E "ELF|executable, |data$" | grep -v -E "\.(md|sh|py|txt|json|cc|h|cpp|c|ld)" || true)
[ -z "$bins" ] || { echo "binary files in source/lingualbridge:"; echo "$bins"; exit 1; }
say "$(find "$LB" -type f | wc -l) files"

echo "[3/4] source/third_party"
T=$SHIP/source/third_party; mkdir -p "$T"
[ "$(git -C "$LLAMA" rev-parse --short=9 HEAD)" = "$LLAMA_COMMIT" ] || { echo "llama.cpp is not at $LLAMA_COMMIT"; exit 1; }
mkdir -p "$T/llama.cpp"; git -C "$LLAMA" archive $LLAMA_COMMIT | tar -x -C "$T/llama.cpp"
echo "llama.cpp $(git -C "$LLAMA" rev-parse HEAD) (https://github.com/ggml-org/llama.cpp), unmodified" > "$T/llama.cpp/SOURCE.txt"
say "llama.cpp $LLAMA_COMMIT: $(du -sh "$T/llama.cpp" | cut -f1)"
rsync -a --exclude 'build*' --exclude '.git' "$ESPEAK/" "$T/espeak-ng-1.52.0/"
say "espeak-ng 1.52.0: $(du -sh "$T/espeak-ng-1.52.0" | cut -f1)"
rsync -a --exclude '.git' "$ESPEAK/build-android/_deps/sonic-git-src/" "$T/sonic/"
echo "sonic fbf75c3d6d846bad3bb3d456cbc5d07d9fd8c104 (https://github.com/waywardgeek/sonic), the commit espeak-ng 1.52.0 pins" > "$T/sonic/SOURCE.txt"
mkdir -p "$T/opencl-headers"; cp -r /usr/include/CL "$T/opencl-headers/"
cp /usr/share/doc/opencl-c-headers/copyright "$T/opencl-headers/COPYRIGHT" 2>/dev/null || true
echo "Khronos OpenCL-Headers $(dpkg -s opencl-c-headers 2>/dev/null | awk '/^Version/{print $2}') (https://github.com/KhronosGroup/OpenCL-Headers)" > "$T/opencl-headers/SOURCE.txt"
say "sonic + OpenCL headers"

echo "[4/4] the app (next to ship/), build/install scripts, manifest"
# android/build_apk.sh output, checked to carry the translator that runs on the phone now
APK=${APK:-$REPO/android/build/LingualBridge.apk}
[ -f "$APK" ] || { echo "no APK at $APK: run android/build_apk.sh first"; exit 1; }
in_apk=$(unzip -p "$APK" lib/arm64-v8a/libs2st_mono.so | sha256sum | cut -c1-64)
on_phone=$($A shell sha256sum $DEV/bin/s2st_mono_live | cut -c1-64)
[ "$in_apk" = "$on_phone" ] || { echo "the APK's translator ($in_apk) is not the phone's ($on_phone)"; exit 1; }
cp "$APK" "$SHIP/../LingualBridge.apk"
say "$(cd "$SHIP/.." && pwd)/LingualBridge.apk: $(du -h "$APK" | cut -f1), translator ${in_apk:0:12} (= the phone's)"
cp "$REPO/harness/scripts/ship/build.sh" "$REPO/harness/scripts/ship/install.sh" "$REPO/harness/scripts/ship/esp.sh" \
   "$REPO/android/install_apk.sh" "$SHIP/"
chmod 755 "$SHIP/build.sh" "$SHIP/install.sh" "$SHIP/esp.sh" "$SHIP/install_apk.sh"
SD=$REPO/harness/scripts/ship/docs
cp "$SD/README.md" "$SD/LICENSES.md" "$SHIP/"; cp "$SD/models-README.md" "$SHIP/models/README.md"
cp "$SD/repo.gitignore" "$SHIP/.gitignore"
( cd "$SHIP" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
say "$(wc -l < "$SHIP/MANIFEST.sha256") files, $(du -sh "$SHIP" | cut -f1) total -> $SHIP"
REPO_OUT=$(cd "$SHIP/.." && pwd)/repo
rm -rf "$REPO_OUT"; mkdir -p "$REPO_OUT"
( cd "$SHIP" && tar -cf - --exclude='./models/*/*' . ) | tar -xf - -C "$REPO_OUT"
big=$(find "$REPO_OUT" -type f -size +50M | wc -l)
say "git-ready copy (no model files): $(du -sh "$REPO_OUT" | cut -f1), $big files over 50 MB -> $REPO_OUT"
