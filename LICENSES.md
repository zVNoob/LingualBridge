# Licences of the bundled components

Items marked **VERIFY** have unclear or restrictive terms. Check them before redistributing this package
beyond evaluation.

## Models

| File | Component | Licence |
|---|---|---|
| `model/qwen3-asr-1.7b-4lang-r7-q4km.gguf` | Qwen3-ASR-1.7B (Alibaba Qwen), fine-tuned by us ("Round 7": vocabulary trimmed to en/vi/zh/ko, quantization-aware fine-tuning) | Apache-2.0 (base model) |
| `model/mmproj-q8_0.gguf` | Qwen3-ASR-1.7B audio encoder | Apache-2.0 |
| `model/hy-mt2-1.8b-q6_k.gguf` | Hy-MT2 1.8B (Tencent Hunyuan translation model) | Tencent Hunyuan licence. **VERIFY:** Tencent's Hunyuan community licences have carried territory and use restrictions |
| `model/silero_vad.onnx` | Silero VAD | MIT |

## Fine-tuning data (ASR Round 7)

The ASR fine-tune used FLEURS (CC-BY-4.0), Common Voice zh-CN (CC0), VoxPopuli (CC0) and VLSP 2020. It also
used a KsponSpeech subset (**VERIFY:** licence undeclared on the mirror we used). No dataset audio is
included in this package.

## TTS voices (Piper VITS, ONNX)

| Voice | Use | Licence |
|---|---|---|
| `en_US-ryan-medium` | English | CC BY-NC-SA 4.0: **non-commercial** |
| `vi_VN-csa-voice-piper-v3-medium` (speaker 2) | Vietnamese | **VERIFY:** published by CakeByVPBank; source dataset lineage unclear |
| `zh_CN-huayan-medium` | Chinese | **VERIFY:** see the voice's MODEL_CARD in the Piper voices repository |
| `piper_ko_female_v1` | Korean | **VERIFY:** no licence stated by the publisher |

## Libraries (source in `source/third_party/`, built by `build.sh`)

| Library | Licence |
|---|---|
| llama.cpp / ggml (`libllama`, `libmtmd`, `libggml*`, incl. the Hexagon `libggml-htp-v*` skels), `source/third_party/llama.cpp` | MIT |
| espeak-ng 1.52.0 (`libespeak-ng.so`, `espeak-ng-data/`), `source/third_party/espeak-ng-1.52.0` | GPL-3.0-or-later (data files: see its COPYING*) |
| sonic (used by espeak-ng), `source/third_party/sonic` | Apache-2.0 |
| Khronos OpenCL headers, `source/third_party/opencl-headers` | Apache-2.0 |
| ONNX Runtime 1.22.0 (downloaded by `build.sh`, not in this package) | MIT |
| `libc++_shared.so` (copied from the Android NDK r30 by `build.sh`) | Apache-2.0 with LLVM exception |
| `libOpenCL.so` (pulled from the phone's `/vendor/lib64` by `build.sh`, not in this package) | Qualcomm Adreno OpenCL loader, part of the phone's firmware |
| Hexagon SDK (needed to build, not in this package) | Qualcomm licence |

## The app (`LingualBridge.apk`, delivered next to this package)

The APK contains only the components listed above, unchanged: the translator built from our code, the llama.cpp /
ggml libraries (including the Hexagon `libggml-htp-v*` skels), ONNX Runtime, espeak-ng with its data, `libc++_shared.so`,
the phone's `libOpenCL.so` loader, the models and voices from `models/` (with the licences above), and our app code
(`source/lingualbridge/android`).

## Our code

`source/` (translator, app, supervisor, button-box firmware): see the project's repository for its licence.
