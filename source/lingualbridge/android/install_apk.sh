#!/bin/bash
# install_apk.sh [-s SERIAL] [APK] -- install LingualBridge.apk over adb and open it. No root.
#
# The APK is self-contained (about 3 GB, models included); without a computer, copying it to the phone and tapping
# it works too. On first start the app copies its models out of the APK (a few seconds, shown on screen).
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
A="adb"; if [ "${1:-}" = -s ]; then A="adb -s $2"; shift 2; fi
APK=${1:-}
if [ -z "$APK" ]; then for c in "$H/LingualBridge.apk" "$H/../LingualBridge.apk" "$H/phone/LingualBridge.apk" "$H/build/LingualBridge.apk"; do
  [ -f "$c" ] && { APK=$c; break; }; done; fi
[ -f "${APK:-}" ] || { echo "no LingualBridge.apk found (usage: install_apk.sh [-s SERIAL] [APK])"; exit 1; }
PKG=com.lingualbridge.translator
$A get-state >/dev/null
echo "installing $APK ($(du -h "$APK" | cut -f1); takes about 1.5 minutes over USB)"
$A install -r "$APK"
$A shell am start -n $PKG/.MainActivity >/dev/null
echo "done. On the phone: allow the microphone, wait for \"Ready\", then press a language pair."
echo "logs: /storage/emulated/0/Documents/LingualBridge/<date-time>/ (adb pull /sdcard/Documents/LingualBridge)"
