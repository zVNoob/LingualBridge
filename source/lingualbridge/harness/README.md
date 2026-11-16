# harness: the translator

C++17 for Android arm64 (Snapdragon 8 Elite). `s2st_mono` runs the whole pipeline in one process: speech
detection, ASR, MT and TTS, one thread each, with the ASR decoder and MT on the NPU and the ASR audio encoder on the
GPU.

## Source (`src/`)

| file | what |
|---|---|
| `mono.cc` | the translator: live microphone or file replay, per-language segmenting, speculative ASR at pauses, language check against the transcript's script, streamed MT clause by clause, TTS playback, NPU invalid-value guard with GPU fallback, temperature guard, button box / app control |
| `pipeline.h` | text handling: ASR output cleaning, MT prompts, MT output cleaning, clause splitting |
| `silero.*`, `vad.*` | speech detection: Silero VAD via ONNX Runtime; energy VAD with an adaptive noise floor |
| `tts.*` | Piper voices via ONNX Runtime + espeak-ng phonemes |
| `main.cc`, `http.*`, `stitch.h` | latency benchmark harness against llama-server (HTTP/SSE client, transcript stitcher) |
| `envrec.cc` | microphone tool: room noise measurement and speech recording (AAudio) |
| `mt_prompt_dump.cc` | writes the exact MT prompts as JSON |
| `vesp.c`, `esp_emu.cc` | virtual button box (pseudo-terminal) for the supervisor and for testing without the ESP32 |

## Scripts (`scripts/`)

| path | what |
|---|---|
| `build_mono.sh`, `build_envrec.sh` | build the translator / microphone tool with the Android NDK |
| `android/` | llama.cpp Android builds (OpenCL, Hexagon), deploy and run helpers |
| `ship/` | the offline package: `build.sh` (rebuild the runtime from source), `install.sh` (push to a rooted phone), `run_live.sh`, `translator.conf`, boot hook, docs |
| `root/` | rooted-phone service: `translator_boot.sh` (start at boot), `live.sh`, `mono_supervise.sh` (long runs with restart), `bench_mode.sh` / `restore.sh` |
| `build_ship.sh`, `build_package.sh`, `setup.sh` | assemble the offline package / phone runtime, on-device setup |
| `bench_eos.sh`, `eos_report.py`, `make_bench_data.py` | latency benchmark: test audio, run, report (percentiles + WER/CER) |
| `thermstat` | temperature readout on the phone |
