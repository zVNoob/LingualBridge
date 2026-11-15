#!/system/bin/sh
# live.sh [SRC,TGT] [extra s2st_mono args] -- talk to the translator (run as root, interactive).
#   adb -s <serial> shell -t "su -c 'sh /data/local/tmp/s2st-qdc/live.sh en,vi'"
# ASR_MODEL=base (env) uses the original Qwen3-ASR-1.7B instead of the Round 6 fine-tune, without
# the GPU fallback copy: its full 152k vocabulary aborts in an OpenCL kernel (error -54, 2026-11-09).
# Then speak; type s + Enter to swap direction, "vi en" to set it, q to quit.
# Per session in /data/local/tmp: live_<time>.jsonl (timings + text), .wav (everything the
# mic heard, for checking ASR mistakes), .err (library logs).
cd /data/local/tmp/s2st-qdc || exit 1
export LD_LIBRARY_PATH=$PWD/lib ADSP_LIBRARY_PATH=$PWD/lib
PAIR=${1:-en,vi}; [ $# -gt 0 ] && shift
for x in $(pidof llama-server); do kill $x; done      # free NPU/GPU memory
BIN=${MONO_BIN:-./bin/s2st_mono_live}
case ${ASR_MODEL:-r6} in
  base) ASR="--asr model/qwen3-asr-1.7b-base-q4km.gguf" ;;
  r6)   ASR="--asr model/qwen3-asr-1.7b-4lang-r6-q4km.gguf --asr-fallback" ;;
  *)    echo "ASR_MODEL must be r6 or base"; exit 2 ;;
esac
T=/data/local/tmp/live_$(date +%m%d_%H%M%S)
echo "loading ${ASR_MODEL:-r6} ASR (~25 s)... logs: $T.*"
exec $BIN --live --pair $PAIR \
  $ASR --mmproj model/mmproj-q8_0.gguf \
  --mt model/hy-mt2-1.8b-q6_k.gguf --voices voices --espeak-data . \
  --asr-dev HTP1 --mt-dev HTP0 --asr-enc-dev GPUOpenCL --segment-langs en,vi,ko \
  --silero model/silero_vad.onnx --min-seg 1.5 --max-temp 85 --out $T.jsonl --rec $T.wav "$@" 2> $T.err
