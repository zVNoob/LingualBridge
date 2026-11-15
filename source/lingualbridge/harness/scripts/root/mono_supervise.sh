#!/system/bin/sh
# mono_supervise.sh LABEL SCRIPT DURATION_S [GAP_MS] [CHUNK]
#
# Runs s2st_mono for DURATION_S seconds in chunks of CHUNK script lines, and keeps going when it fails:
#   - crash (killed by a signal): logged with the error tail, restarted after 3 s;
#     gives up after 3 crashes inside 120 s (a crash loop is a bug, not bad luck)
#   - thermal stop (s2st_mono's own --max-temp 85, or the 88 C watchdog below): logged, then waits
#     until NSP and CPU are below 65 C before the next chunk
#   - any other non-zero exit (bad arguments, missing files): stops at once
# s2st_mono writes its JSONL only when a run ends, so chunking bounds what a crash can lose.
# Each chunk reloads the models (about 10 s of lighter load).
#
# Output in /data/local/tmp: LABEL.jsonl (all chunks), LABEL.tsv (temperatures and power every 5 s),
# LABEL.events (one line per start, crash, thermal stop, cool-down), LABEL.parts/ (per-chunk logs).
# Run as root, detached:  setsid nohup sh mono_supervise.sh stage1 /data/local/tmp/soak_script.txt 1200 1000 10 &

LABEL=$1; SCRIPT=$2; DURATION=$3; GAP=${4:-1000}; CHUNK=${5:-10}
[ -n "$LABEL" ] && [ -f "$SCRIPT" ] && [ -n "$DURATION" ] || { echo "usage: $0 LABEL SCRIPT DURATION_S [GAP_MS] [CHUNK]"; exit 2; }
T=/data/local/tmp; D=$T/s2st-qdc; L=$T/$LABEL; P=$L.parts
cd $D || exit 2
BIN=${MONO_BIN:-./bin/s2st_mono}   # override to test another build
export LD_LIBRARY_PATH=$PWD/lib ADSP_LIBRARY_PATH=$PWD/lib
rm -rf $P; mkdir -p $P; : > $L.jsonl; : > $L.events
B=/sys/class/power_supply/battery; U=/sys/class/power_supply/usb
zmax() { m=0; for z in /sys/class/thermal/thermal_zone*; do case "$(cat $z/type)" in $1) v=$(cat $z/temp 2>/dev/null); [ "${v:-0}" -gt "$m" ] && m=$v;; esac; done; echo $m; }
ev() { echo "$(date +%T) $*" >> $L.events; }

for x in $(pidof llama-server); do kill $x; done      # free NPU/GPU memory; servers are not restarted

# sampler + 88 C watchdog, for the whole session
echo "t nsp cpu pmic batt pct batt_ma usb_mv usb_ma status chg_uah" > $L.tsv
( while [ ! -f $P/STOP ]; do
    n=$(zmax 'nsp*'); c=$(zmax 'cpu*'); p=$(zmax 'pmih010x_lite_tz')
    echo "$(date +%T) $n $c $p $(cat $B/temp) $(cat $B/capacity) $(cat $B/current_now) $(($(cat $U/voltage_now)/1000)) $(($(cat $U/current_now)/1000)) $(cat $B/status) $(cat $B/charge_counter)" >> $L.tsv
    if [ "$n" -ge 88000 ] || [ "$c" -ge 88000 ]; then
      m=$(pidof $(basename $BIN)); [ -n "$m" ] && { echo "nsp=$n cpu=$c" > $P/WATCHDOG; kill $m; }
    fi
    sleep 5
  done ) &
SAMPLER=$!

N=$(wc -l < $SCRIPT); START=$(date +%s); END=$((START + DURATION)); OFF=0; I=0; CRASHES=""
ev "session start bin=$BIN label=$LABEL duration=${DURATION}s gap=${GAP}ms chunk=$CHUNK items=$N"
while [ $(date +%s) -lt $END ]; do
  I=$((I + 1)); C=$P/chunk$I
  awk -v o=$OFF -v k=$CHUNK -v n=$N 'BEGIN{} {l[NR-1]=$0} END{for(i=0;i<k;i++) print l[(o+i)%n]}' $SCRIPT > $C.txt
  OFF=$(((OFF + CHUNK) % N)); rm -f $P/WATCHDOG
  ev "chunk $I start"
  $BIN --script $C.txt --asr model/qwen3-asr-1.7b-4lang-r6-q4km.gguf --mmproj model/mmproj-q8_0.gguf \
    --mt model/hy-mt2-1.8b-q6_k.gguf --voices voices --espeak-data . \
    --asr-dev HTP0 --asr-enc-dev GPUOpenCL --asr-fallback --segment-langs en,vi,ko \
    --gap-ms $GAP --max-temp 85 --out $C.jsonl --out-wav /dev/null > $C.out 2> $C.err
  RC=$?
  [ -f $C.jsonl ] && cat $C.jsonl >> $L.jsonl
  if [ -f $P/WATCHDOG ] || grep -q 'STOPPED: over --max-temp' $C.out 2>/dev/null; then
    ev "chunk $I THERMAL_STOP rc=$RC $(cat $P/WATCHDOG 2>/dev/null)"
    W=0
    while [ $(zmax 'nsp*') -ge 65000 ] || [ $(zmax 'cpu*') -ge 65000 ]; do sleep 5; W=$((W + 5)); [ $W -ge 600 ] && break; done
    ev "cooled after ${W}s nsp=$(zmax 'nsp*') cpu=$(zmax 'cpu*')"
  elif [ $RC -ge 128 ]; then
    NOW=$(date +%s); CRASHES="$CRASHES $NOW"
    ev "chunk $I CRASH signal=$((RC - 128)) | $(grep -E 'GGML_ASSERT|Segmentation|Abort|error' $C.err | tail -1 | cut -c1-160)"
    R=0; for t in $CRASHES; do [ $((NOW - t)) -le 120 ] && R=$((R + 1)); done
    [ $R -ge 3 ] && { ev "GIVE_UP: $R crashes within 120 s"; break; }
    sleep 3
  elif [ $RC -ne 0 ]; then
    ev "chunk $I FAILED rc=$RC (not a crash; stopping) | $(tail -1 $C.err | cut -c1-160)"; break
  else
    ev "chunk $I ok utterances=$(grep -c . $C.jsonl)"
  fi
done
touch $P/STOP; wait $SAMPLER 2>/dev/null
ev "session end chunks=$I utterances=$(grep -c . $L.jsonl) elapsed=$(( $(date +%s) - START ))s"
echo SESSION_DONE >> $L.events
