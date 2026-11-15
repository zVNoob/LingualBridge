#!/bin/sh
# esp.sh -- press the virtual button box over adb (needs ESP_DEV=virtual in translator.conf, the default).
#
#   ./esp.sh 1|2|3      mode 1 = en<->vi, 2 = zh<->vi, 3 = ko<->vi (like clicking button N)
#   ./esp.sh rest       unload the models (like holding all three buttons)
#   ./esp.sh + | -      volume up / down
#   ./esp.sh            show the state (what the box's LEDs would show)
#   ./esp.sh log        follow the box log (presses and answers)
# Several phones attached: SERIAL=<adb serial> ./esp.sh ...
A="adb"; [ -n "$SERIAL" ] && A="adb -s $SERIAL"
D=/data/local/tmp/s2st-qdc
case "${1:-}" in
  "") ;;
  rest) $A shell su -c "'printf 0 > $D/esp.in'" ;;
  [1-9]|+|-) $A shell su -c "'printf %s $1 > $D/esp.in'" ;;
  log) exec $A shell su -c "'tail -n 20 -f /data/local/tmp/esp.log'" ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
[ -n "${1:-}" ] && sleep 1
$A shell su -c "'cat $D/esp.state'"
