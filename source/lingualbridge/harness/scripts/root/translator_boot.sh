#!/system/bin/sh
# translator_boot.sh -- start the translator after boot and keep it running.
#
# NOT REGISTERED. To start it at boot (Magisk / KernelSU, root), either:
#   early, ~10-15 s after power-on (with ESP_DEV: the ESP is answered while Android still boots):
#     echo 'setsid nohup sh /data/local/tmp/s2st-qdc/translator_boot.sh >/dev/null 2>&1 &' \
#       > /data/adb/post-fs-data.d/translator.sh && chmod 755 /data/adb/post-fs-data.d/translator.sh
#     (post-fs-data scripts block the boot until they return: hence the background launch)
#   or late, once Android is up (30-60 s):
#     cp translator_boot.sh /data/adb/service.d/ && chmod 755 /data/adb/service.d/translator_boot.sh
# To try it by hand:  su -c 'setsid nohup sh translator_boot.sh >/dev/null 2>&1 &'
# Only one instance runs (lock in /dev, which is cleared at every boot).
#
# Steps, each logged to /data/local/tmp/translator.log:
#   1. wait for sys.boot_completed       } with ESP_DEV these two are start conditions instead:
#   2. wait for swap                     } the ESP is served from the first second, a mode
#      (swap_ready below)                } asked for during boot starts once both hold
#      - our rooted dev phone (swapfile.sh installed in service.d): wait for /data/swapfile. That
#        script turns zram OFF once the file is on, so starting on zram would have it swapoff'd
#        under the loaded models.
#      - any other phone, e.g. a stock one with Oplus zram+hybridswap ("RAM expansion"): any active
#        swap. Measured 2026-11-13 (WORKLOG §24): stock zram runs the live model set, +2 % latency.
#   3. optionally wait for the ESP32 serial link (/dev/ttyACM*)
#   4. wait until the battery is charging or above MIN_BATT, and NSP/CPU are below COOL_C
#      (after a full drain the phone boots as soon as power returns; let it charge first)
#   5. run TRANSLATOR_CMD from the config and supervise it:
#        - exit 0                -> deliberate stop, not restarted
#        - "THERMAL STOP" in log -> wait until cool, restart
#        - killed by a signal    -> restart after 5 s; give up after 3 crashes within 300 s
#        - other non-zero exit   -> configuration error, give up
#
# With ESP_DEV set, the ESP32 mode switch drives it instead. One byte per message, both ways:
#   ESP -> phone: '1'..'9' pick a mode, '0' rest, 'W' watchdog (every 60-120 s, 5-10 s while loading)
#                 '+' / '-' volume step (only sent while a mode is live: handled by s2st_mono)
#   phone -> ESP: the digit once that mode is live (LED solid), '0' once at rest with nothing
#                 loaded, 'W' back for every 'W' followed by the current state (mode digit, '0',
#                 'H' or 'E': an ESP that reset resyncs), 'H' too hot / holding a start back,
#                 'E' failed (crashed repeatedly or could not start; resting until the next press)
# While the translator runs it owns the port (s2st_mono --esp: modes 1..N switch instantly, '0'
# makes it exit, 'W' answered even while loading). Otherwise this script serves it:
#   rest: nothing loaded. Says '0' at start (resync after a phone reboot), answers 'W' and '0'.
#   a digit: start TRANSLATOR_CMD --esp ESP_DEV --esp-mode N once all of these allow it (until then
#     'W' is still answered, a later digit replaces it, '0' cancels):
#       - MIN_REST s since the last deliberate unload (no load/unload churn)
#       - fewer than MAX_STARTS starts in START_WINDOW s (0 = no limit)         else 'H'
#       - battery and temperature (wait_ready's rules)                           else 'H'
#   translator exit 0 -> '0', rest.  THERMAL STOP -> 'H', restart in the same mode once cool.
#   crash -> restart after 5 s; 3 within 300 s, or a non-crash failure -> 'E', rest.
#   TRANSLATOR_CMD must not contain --pair (the mode sets it).
#
# Config: $D/translator.conf, sourced as shell. No config or empty TRANSLATOR_CMD -> log
# and exit; nothing starts. Variables (defaults shown):
#   TRANSLATOR_CMD=""   command line, run with sh -c from $D, LD/ADSP_LIBRARY_PATH=$D/lib
#   WAIT_ESP=0          1 = wait up to ESP_TIMEOUT s for /dev/ttyACM* (start anyway after)
#   ESP_TIMEOUT=60
#   SWAP_TIMEOUT=300    give up (do not start) if the swap file is not on by then
#   MIN_BATT=15         percent; ignored while charging
#   COOL_C=60           start/restart only when NSP and CPU are below this
#   ESP_DEV=""          e.g. /dev/ttyACM0: ESP32 mode switch drives start / rest (see above)
#                       virtual: bin/vesp makes a virtual box at $D/esp.tty; press it over adb with
#                       `printf 2 > $D/esp.in` (or esp.sh on the computer), state in $D/esp.state. A real box
#                       on /dev/ttyACM* is relayed through it, so both work and the box can be hot-plugged
#   MIN_REST=30  MAX_STARTS=5  START_WINDOW=600     ESP mode only (see above)
#   START_MODE=""       ESP mode only: a mode (1-9) to start when the supervisor starts, as if pressed
#                       (e.g. 1 = en<->vi); the ESP can still switch or rest it
#
# Control: touch $D/translator.stop -> the running translator is killed and not restarted
# (also blocks the next boot until the file is removed).

D=/data/local/tmp/s2st-qdc
LOG=${TB_LOG:-/data/local/tmp/translator.log}   # TB_* overrides are for testing only
CONF=${TB_CONF:-$D/translator.conf}
STOP=${TB_STOP:-$D/translator.stop}
PIDF=$D/translator.pid
B=/sys/class/power_supply/battery

[ -f $LOG ] && [ $(wc -c < $LOG) -gt 1048576 ] && mv -f $LOG $LOG.1
log() { echo "$(date '+%F %T') $*" >> $LOG; }
zmax() { m=0; for z in /sys/class/thermal/thermal_zone*; do case "$(cat $z/type)" in $1) v=$(cat $z/temp 2>/dev/null); [ "${v:-0}" -gt "$m" ] && m=$v;; esac; done; echo $((m / 1000)); }
stopped() { [ -f $STOP ] && { log "stop file present ($STOP); exiting"; rm -f $PIDF; exit 0; }; }

# Run as a child, never as a session leader (the launcher uses setsid): a session leader that opens
# the ESP's tty (fd 3 below) makes it its controlling terminal, and then the reads run under
# `timeout` (another process group) are stopped by SIGTTIN. A non-leader cannot acquire one.
if [ -z "$TB_CHILD" ]; then TB_CHILD=1 sh "$0" "$@" & exit 0; fi

LOCK=/dev/translator_boot.pid
if [ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then
  log "already running (pid $(cat $LOCK)); exiting"; exit 0
fi
echo $$ > $LOCK
log "=== translator_boot start (pid $$)"
stopped

SWAPFILE_SH=/data/adb/service.d/swapfile.sh
swap_ready() {  # 0 when the swap this phone is meant to have is on
  if [ -x $SWAPFILE_SH ]; then grep -q '^/data/swapfile' /proc/swaps
  else [ "$(awk '/^SwapTotal/{print $2}' /proc/meminfo)" -gt 0 ]; fi
}
swap_what() { [ -x $SWAPFILE_SH ] && echo "swap file" || echo "swap (zram)"; }

TRANSLATOR_CMD=""; START_MODE=""; WAIT_ESP=0; ESP_TIMEOUT=60; SWAP_TIMEOUT=300; MIN_BATT=15; COOL_C=60; ESP_DEV=""
MIN_REST=30; MAX_STARTS=5; START_WINDOW=600
[ -f $CONF ] && . $CONF
[ -n "$TRANSLATOR_CMD" ] || { log "no TRANSLATOR_CMD in $CONF; nothing to start"; exit 0; }

if [ "$ESP_DEV" = virtual ]; then   # virtual button box (see the header); one instance, kept across restarts
  ESP_DEV=$D/esp.tty
  if ! pgrep -f "bin/vesp $ESP_DEV" >/dev/null; then
    setsid $D/bin/vesp $ESP_DEV $D/esp.in $D/esp.state /data/local/tmp/esp.log </dev/null >/dev/null 2>&1 &
    sleep 1
  fi
  log "virtual button box: $ESP_DEV (press: printf N > $D/esp.in; state: $D/esp.state)"
fi

if [ -z "$ESP_DEV" ]; then   # with ESP_DEV: start conditions in can_start(), the ESP is served meanwhile
  until [ "$(getprop sys.boot_completed)" = 1 ]; do sleep 5; done
  log "boot completed"

  W=0
  until swap_ready; do
    sleep 5; W=$((W + 5))
    [ $W -ge $SWAP_TIMEOUT ] && { log "$(swap_what) not active after ${SWAP_TIMEOUT}s; not starting (see /data/local/tmp/swapfile.log)"; exit 1; }
  done
  log "$(swap_what) active after ${W}s"
fi

if [ "$WAIT_ESP" = 1 ] && [ -z "$ESP_DEV" ]; then
  W=0
  until ls /dev/ttyACM* >/dev/null 2>&1; do
    sleep 2; W=$((W + 2)); [ $W -ge $ESP_TIMEOUT ] && break
  done
  if ls /dev/ttyACM* >/dev/null 2>&1; then log "ESP link: $(ls /dev/ttyACM* | tr '\n' ' ')"
  else log "no ESP link after ${ESP_TIMEOUT}s; starting without it"; fi
fi

wait_ready() {   # battery and temperature; logs only when it actually has to wait
  W=0
  while :; do
    stopped
    cap=$(cat $B/capacity); st=$(cat $B/status); n=$(zmax 'nsp*'); c=$(zmax 'cpu*')
    if { [ "$st" = Charging ] || [ "$st" = Full ] || [ "$cap" -ge "$MIN_BATT" ]; } && [ $n -lt $COOL_C ] && [ $c -lt $COOL_C ]; then
      [ $W -gt 0 ] && log "ready after ${W}s: battery ${cap}% $st, nsp ${n}C cpu ${c}C"
      return
    fi
    [ $((W % 60)) = 0 ] && log "waiting: battery ${cap}% $st (min $MIN_BATT), nsp ${n}C cpu ${c}C (max $COOL_C)"
    sleep 10; W=$((W + 10))
  done
}

cd $D || { log "no $D"; exit 1; }
export LD_LIBRARY_PATH=$D/lib ADSP_LIBRARY_PATH=$D/lib
CRASHES=""; RUN=0

# Run CMD until it stops for good. Returns 0 after a normal exit (exit 0), 1 when it gave up
# (repeated crashes, or a non-zero exit that is not a crash).
supervise() {
  CMD=$1
  while :; do
    wait_ready
    RUN=$((RUN + 1)); OUT=/data/local/tmp/translator.run$((RUN % 3)).log   # keep the last 3 runs
    log "run $RUN: $CMD"
    sh -c "exec $CMD" 3<&- > $OUT 2>&1 &   # the translator opens the port itself
    P=$!; echo $P > $PIDF
    # watch for the stop file while it runs
    while kill -0 $P 2>/dev/null; do
      [ -f $STOP ] && { log "stop file: killing $P"; kill $P; }
      sleep 2
    done
    wait $P; RC=$?; rm -f $PIDF
    stopped
    if grep -q 'THERMAL STOP' $OUT; then
      log "run $RUN thermal stop rc=$RC: $(grep 'THERMAL STOP' $OUT | tail -1)"
    elif [ $RC -ge 128 ]; then
      NOW=$(date +%s); CRASHES="$CRASHES $NOW"
      log "run $RUN CRASH signal=$((RC - 128)) | $(grep -E 'GGML_ASSERT|Segmentation|Abort|error' $OUT | tail -1 | cut -c1-160)"
      R=0; for t in $CRASHES; do [ $((NOW - t)) -le 300 ] && R=$((R + 1)); done
      [ $R -ge 3 ] && { log "GIVE_UP: $R crashes within 300 s"; CRASHES=""; return 1; }
      sleep 5
    elif [ $RC -eq 0 ]; then
      log "run $RUN exited normally"; return 0
    else
      log "run $RUN FAILED rc=$RC (not a crash) | $(tail -1 $OUT | cut -c1-160)"; return 1
    fi
  done
}

if [ -z "$ESP_DEV" ]; then
  supervise "$TRANSLATOR_CMD" && { log "not restarting"; exit 0; }
  exit 1
fi

# ESP-driven (see the header). This loop runs whenever the translator does not; one pass per byte
# or per second.
# The port stays open on fd 3 for the life of this script, translator runs included. When the last
# open file on a tty closes, Linux drops its unread input, and while it is closed the host does not
# poll the ESP at all: with one open/close per byte, the 'W' of "W2" was read and the '2' lost
# (the ESP blinked forever after a reboot, 2026-11-09).
esp_ready() {   # wait for the port, open it on fd 3, make it raw (one byte at a time, no echo)
  exec 3<&- 2>/dev/null
  until [ -c "$ESP_DEV" ]; do stopped; sleep 2; done
  exec 3<>"$ESP_DEV"
  stty -F "$ESP_DEV" raw -echo 2>/dev/null || log "stty on $ESP_DEV failed"
}
esp_send() { printf "$1" >&3 2>/dev/null || log "could not write to $ESP_DEV"; }
status() {      # 'H' / 'E' / '' -- sent when it changes, and again after each 'W' answer
  [ "$1" = "$STATUS" ] && return
  STATUS=$1; [ -n "$STATUS" ] && esp_send "$STATUS"
}
can_start() {   # 0 = start now; otherwise HOLD says why (logged once a minute)
  NOW=$(date +%s)
  [ "$(getprop sys.boot_completed)" = 1 ] || { HOLD="booting"; return 1; }
  swap_ready || { HOLD="swap file not on yet"; return 1; }
  [ $NOW -lt $NEXT_START ] && { HOLD="rest time"; return 1; }
  if [ "$MAX_STARTS" -gt 0 ]; then
    R=0; for t in $STARTS; do [ $((NOW - t)) -lt $START_WINDOW ] && R=$((R + 1)); done
    [ $R -ge $MAX_STARTS ] && { HOLD="$R starts within ${START_WINDOW}s"; return 1; }
  fi
  cap=$(cat $B/capacity); st=$(cat $B/status); n=$(zmax 'nsp*'); c=$(zmax 'cpu*')
  { [ "$st" = Charging ] || [ "$st" = Full ] || [ "$cap" -ge "$MIN_BATT" ]; } || { HOLD="battery ${cap}% $st (min $MIN_BATT)"; return 1; }
  [ $n -lt $COOL_C ] && [ $c -lt $COOL_C ] || { HOLD="nsp ${n}C cpu ${c}C (max $COOL_C)"; return 1; }
  return 0
}
run_mode() {    # one translator run for mode $1; sets MODE (what to restart, '' = rest) and NEXT_START
  RUN=$((RUN + 1)); OUT=/data/local/tmp/translator.run$((RUN % 3)).log
  STARTS="$STARTS $(date +%s)"
  CMD="$TRANSLATOR_CMD --esp $ESP_DEV --esp-mode $1"
  log "run $RUN (mode $1): $CMD"
  sh -c "exec $CMD" 3<&- > $OUT 2>&1 &   # the translator opens the port itself
  P=$!; echo $P > $PIDF
  while kill -0 $P 2>/dev/null; do
    [ -f $STOP ] && { log "stop file: killing $P"; kill $P; }
    sleep 1
  done
  wait $P; RC=$?; rm -f $PIDF
  stopped
  LAST=$(grep -o 'ESP: mode [0-9]' $OUT | tail -1 | cut -c11)   # the mode it ended in
  [ -n "$LAST" ] && [ "$LAST" != 0 ] || LAST=$1
  NOW=$(date +%s)
  if grep -q 'THERMAL STOP' $OUT; then
    log "run $RUN thermal stop: $(grep 'THERMAL STOP' $OUT | tail -1)"
    MODE=$LAST; NEXT_START=$NOW; STATUS=H                 # the translator already sent 'H'
  elif [ $RC -eq 0 ]; then
    log "run $RUN ended: rest"
    MODE=""; NEXT_START=$((NOW + MIN_REST)); STATUS=""; esp_send 0
  elif [ $RC -ge 128 ]; then
    CRASHES="$CRASHES $NOW"
    log "run $RUN CRASH signal=$((RC - 128)) | $(grep -E 'GGML_ASSERT|Segmentation|Abort|error' $OUT | tail -1 | cut -c1-160)"
    R=0; for t in $CRASHES; do [ $((NOW - t)) -le 300 ] && R=$((R + 1)); done
    if [ $R -ge 3 ]; then log "GIVE_UP: $R crashes within 300 s; resting"; CRASHES=""; MODE=""; STATUS=""; status E
    else MODE=$LAST; NEXT_START=$((NOW + 5)); fi
  else
    log "run $RUN FAILED rc=$RC | $(tail -1 $OUT | cut -c1-160); resting"
    MODE=""; STATUS=""; status E
  fi
}

esp_ready; esp_send 0
MODE=""; STATUS=""; NEXT_START=0; STARTS=""; LOGGED=0
log "resting; serving $ESP_DEV"
case "$START_MODE" in [1-9]) MODE=$START_MODE; log "START_MODE: mode $MODE queued" ;; esac
while :; do
  stopped
  C=$(timeout 1 dd bs=1 count=1 <&3 2>/dev/null); RC=$?
  if [ -z "$C" ] && [ $RC -ne 124 ]; then   # not a 1 s timeout: the ESP went away (EOF / EIO)
    log "$ESP_DEV gone; waiting for it"; esp_ready; esp_send 0; STATUS=""; continue
  fi
  case "$C" in
    W) esp_send W                                    # then our state, for an ESP that reset
       if [ -n "$STATUS" ]; then esp_send "$STATUS"; elif [ -z "$MODE" ]; then esp_send 0; fi ;;
    0) [ -n "$MODE" ] && log "ESP: 0, start of mode $MODE cancelled"; MODE=""; STATUS=""; esp_send 0 ;;
    [1-9]) [ "$C" != "$MODE" ] && log "ESP: mode $C"; MODE=$C; [ "$STATUS" = E ] && STATUS="" ;;
  esac
  [ -n "$MODE" ] || continue
  if can_start; then
    STATUS=""; LOGGED=0
    run_mode $MODE
    [ -z "$MODE" ] && log "resting; serving $ESP_DEV"
  else
    case "$HOLD" in "rest time"|booting|"swap file"*) ;; *) status H ;; esac   # these: just keep blinking
    NOW=$(date +%s); [ $((NOW - LOGGED)) -ge 60 ] && { log "mode $MODE held: $HOLD"; LOGGED=$NOW; }
  fi
done
