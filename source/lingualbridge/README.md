# LingualBridge source

On-device **speech-to-speech translation** between Vietnamese and English, Chinese and Korean, running fully
offline on a Snapdragon 8 Elite phone (OnePlus 13).

```
mic → VAD → ASR (Qwen3-ASR-1.7B, fine-tuned) → MT (Hy-MT2-1.8B) → TTS (Piper) → speaker
      CPU   GPU (audio encoder) + NPU (decoder)   NPU               CPU
```

How to build, install and use it: the `README.md` at the repository root. Measured results: the submission report.

## Map

| path | what |
|---|---|
| `harness/` | the translator in C++ (`src/`), its build scripts and the phone-side scripts (`scripts/`); see its README |
| `android/` | the Android app (Java): starts the translator, shows the transcript, pair / Rest / volume buttons; `build_apk.sh` packs it with the runtime and models |
| `esp32/` | firmware of the optional USB button box (ESP32-C3) |
| `patches/` | local llama.cpp fixes needed to convert the fine-tuned ASR model to GGUF |
| `VERSION.txt` | the exact revision |

Model weights are not in git; `models/README.md` at the repository root lists them with their checksums.
