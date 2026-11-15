#!/system/bin/sh
# run_live.sh [SRC,TGT] [extra s2st_mono args] -- start the translator by hand, no ESP, no supervisor.
#   adb shell -t "su -c 'sh /data/local/tmp/s2st-qdc/run_live.sh en,vi'"
# Same flags as translator.conf (live model set). Speak; type s + Enter to swap direction, q to quit.
# Logs per session: /data/local/tmp/live_<time>.jsonl (timings + text) and .err (library logs).
cd /data/local/tmp/s2st-qdc || exit 1
export LD_LIBRARY_PATH=$PWD/lib ADSP_LIBRARY_PATH=$PWD/lib
PAIR=${1:-en,vi}; [ $# -gt 0 ] && shift
T=/data/local/tmp/live_$(date +%m%d_%H%M%S)
echo "loading (~25 s)... logs: $T.*"
exec ./bin/s2st_mono_live --live --pair $PAIR \
  --asr model/qwen3-asr-1.7b-4lang-r7-q4km.gguf --mmproj model/mmproj-q8_0.gguf --mt model/hy-mt2-1.8b-q6_k.gguf \
  --voices voices --espeak-data . --asr-dev HTP1 --mt-dev HTP0 --asr-enc-dev GPUOpenCL --asr-fallback \
  --segment-langs en,vi,ko --no-too-fast --max-temp 85 --silero model/silero_vad.onnx --min-seg 1.5 \
  --out $T.jsonl "$@" 2> $T.err
