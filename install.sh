#!/bin/bash
# install.sh [SERIAL] -- copy phone/s2st-qdc (made by ./build.sh) to the phone; with root (Magisk/KernelSU)
# also start it at every boot and start it now.
set -e
cd "$(dirname "$0")"
[ -x phone/s2st-qdc/bin/s2st_mono_live ] || { echo "phone/ not built yet: run ./build.sh first"; exit 1; }
A="adb"; [ -n "${1:-}" ] && A="adb -s $1"
$A get-state >/dev/null
echo "pushing phone/s2st-qdc -> /data/local/tmp/s2st-qdc (about 4 GB)"
$A push phone/s2st-qdc/. /data/local/tmp/s2st-qdc/
$A shell chmod 755 /data/local/tmp/s2st-qdc/bin/s2st_mono_live /data/local/tmp/s2st-qdc/bin/vesp /data/local/tmp/s2st-qdc/translator_boot.sh /data/local/tmp/s2st-qdc/run_live.sh
if $A shell su -c true >/dev/null 2>&1; then
  $A push phone/boot/translator.sh /data/local/tmp/translator_hook.sh
  $A shell su -c "'cp /data/local/tmp/translator_hook.sh /data/adb/post-fs-data.d/translator.sh && chmod 755 /data/adb/post-fs-data.d/translator.sh && rm /data/local/tmp/translator_hook.sh'"
  echo "root: boot hook installed; starting the supervisor now"
  $A shell su -c "'setsid nohup sh /data/local/tmp/s2st-qdc/translator_boot.sh >/dev/null 2>&1 &'"
else
  echo "no root: boot start not installed. Start by hand: adb shell -t sh /data/local/tmp/s2st-qdc/run_live.sh en,vi"
fi
