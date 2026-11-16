# LingualBridge: on-device speech-to-speech translator

A speech-to-speech translator that runs entirely on the phone: no network, no cloud. You speak and it
answers in the other language. Built for, and tested on, a **OnePlus 13 (Snapdragon 8 Elite)**.

```
mic -> VAD (Silero) -> ASR (Qwen3-ASR-1.7B, fine-tuned) -> MT (Hy-MT2 1.8B) -> TTS (Piper) -> speaker
        CPU             NPU (Hexagon) + GPU encoder          NPU (Hexagon)        CPU
```

Language pairs: **English↔Vietnamese, Chinese↔Vietnamese, Korean↔Vietnamese**. The direction is automatic:
within the selected pair, it detects which language was spoken and translates into the other.

## Quick start (any phone, no root): `LingualBridge.apk`

The app is **`LingualBridge.apk`**, delivered next to this package: one self-contained file of about 3 GB, models
included. Install it either way:

- **Without a computer:** copy `LingualBridge.apk` to the phone and tap it (allow installing from that source when
  Android asks).
- **With adb** (USB debugging on): `./install_apk.sh path/to/LingualBridge.apk` (add `-s <adb-serial>` when several
  devices are attached). About 1.5 minutes over USB.

Then on the phone:

1. Open **LingualBridge**. Allow the microphone (and notifications, for the status). On the first start it copies
   its models out of the APK (shown as "Preparing the models … %", about 1–1.5 minutes), then shows **Ready**.
2. Press a language pair: **1 English ↔ Vietnamese**, **2 Chinese ↔ Vietnamese** or **3 Korean ↔ Vietnamese**.
   The first load takes about 45 s, later ones about 20 s; switching between pairs is instant.
3. When it shows **"Live … Speak."**, speak either language of the pair. The translation is spoken, and shown
   on screen (what was heard and what was said).

**Rest** unloads the models; **Vol − / Vol +** set the output volume. The translator keeps running with the
screen off or another app in front (a notification shows its state). Turn on airplane mode at any time:
nothing needs the network.

**Logs** (readable without root, over USB or with any file manager): `Documents/LingualBridge/<date-time>/` on the
phone, one folder per app start (`/storage/emulated/0/Documents/LingualBridge`, or `adb pull /sdcard/Documents/LingualBridge`):

| File | What |
|---|---|
| `translator.log` | the translator's own output: every utterance with its timings, heard text and translation |
| `translator-DATE-TIME.jsonl` | one per run, written when the run ends (Rest or switching off): one line per utterance with all timings |
| `app.log` | the app: starts, button presses, exits |
| `esp.log` | the button-box link (presses and answers) |

## Models

The offline package (`LingualBridge.tar.xz`) has them in `models/`. The git repository leaves them out (3.0 GB, too large
for git): download `LingualBridge.tar.xz` from Google Drive (https://drive.google.com/drive/folders/1P6WGzBIx4_YqjPX4suEpygSESD-evS_H?usp=sharing); `models/README.md` shows how to copy only the
models in and check them. They are needed only to build (`build.sh`) or for the rooted install; the app already
contains them.

## What is in this folder

| Path | What |
|---|---|
| `install_apk.sh` | installs `LingualBridge.apk` over adb and opens it (see Quick start) |
| `models/` | the models (not in the git repository: see `models/README.md`) |
| `models/asr/` | ASR: `qwen3-asr-1.7b-4lang-r7-q4km.gguf` (our fine-tune of Qwen3-ASR-1.7B) + audio encoder `mmproj-q8_0.gguf` |
| `models/mt/` | MT: `hy-mt2-1.8b-q6_k.gguf` |
| `models/vad/` | `silero_vad.onnx` |
| `models/tts/` | Piper voices: en ryan-medium, vi CSA v3 (speaker 2), zh huayan, ko female v1 |
| `build.sh` | builds everything from `source/` + `models/`: the app `phone/LingualBridge.apk` (same as the delivered one), the rooted runtime `phone/s2st-qdc`, the button-box firmware |
| `install.sh` | **rooted phones:** copies `phone/s2st-qdc` to the phone and starts it at every boot, driven by the USB button box |
| `esp.sh` | rooted install: the button box's buttons from the computer (`./esp.sh 2`, `./esp.sh rest`, …) |
| `source/lingualbridge/` | our code: translator (`harness/src`), app (`android/`), supervisor and config (`harness/scripts/root`, `harness/scripts/ship`), button-box firmware (`esp32/`), docs. `VERSION.txt` gives the exact revision |
| `source/third_party/` | llama.cpp (commit 25747b08e, unmodified), espeak-ng 1.52.0, sonic, Khronos OpenCL headers |
| `LICENSES.md` | licences of the models, voices and libraries |
| `MANIFEST.sha256` | checksums of every file (`sha256sum -c MANIFEST.sha256`) |

## Requirements

- OnePlus 13 or another Snapdragon 8 Elite phone, Android 15, about **7 GB** free storage (the APK and the models
  copied out of it on first start).
- **Memory:** the translator pins about 7.3 GB (NPU and GPU buffers). Stock "RAM expansion" (zram) is fine.
- **Root is not needed** for the app. It is only needed for the rooted install (`install.sh`): start at boot
  and the USB button box.

## How the app works

The app is a thin wrapper around the native translator, the same program as the rooted install:

- The translator (`libs2st_mono.so` in the APK) and its libraries are packed as native libraries, which Android
  lets an app run. The models and voices are stored in the APK and copied to the app's folder on first start. The app starts it in a foreground service (microphone), so it keeps working in the background.
- The app is the button box: the translator expects a USB button box on a serial port; the app gives it a
  virtual one (`libvesp.so`, a pseudo-terminal) and turns the on-screen buttons into its presses.
- The NPU (Hexagon, via FastRPC) and the GPU (Adreno, OpenCL) are used from the app as from the rooted install.
- It pauses itself when the phone reports severe heat, and restarts once cool.

## Build (optional: reproduces the APK and the runtime from source)

On Linux x86_64, with:

| Tool | Version / note |
|---|---|
| Android NDK | r30 (`30.0.16248370`), set with `NDK=...` |
| Qualcomm Hexagon SDK | **6.6.0.0** with Hexagon tools 19.0.07 (`HEXAGON_SDK_ROOT=...`); free download from Qualcomm, not redistributable |
| build tools | cmake ≥ 3.22, make, a host C/C++ compiler, curl, unzip |
| the app | a JDK (17+), Android SDK build-tools 36+ and a platform `android.jar` (`SDK=...`) |
| the phone | connected over adb: its `/vendor/lib64/libOpenCL.so` is linked against and bundled. Or set `OPENCL_LIB=` |
| firmware (optional) | `riscv64-unknown-elf` gcc + picolibc; see `source/lingualbridge/esp32/README.md` |

```sh
NDK=~/Android/Sdk/ndk/30.0.16248370 HEXAGON_SDK_ROOT=/opt/hexagon/Hexagon_SDK/6.6.0.0 ./build.sh
./install_apk.sh phone/LingualBridge.apk       # the app you built (uninstall the delivered one first: different signing key)
```

- **Time:** about 10 minutes.
- **Downloads:** only ONNX Runtime 1.22.0 (Microsoft's official Android release, from Maven Central), checked against a fixed sha256.

**Verified 2026-11-13/15:** the build reproduces the deployed translator binary, the button-box firmware and
ONNX Runtime byte for byte; the llama.cpp libraries differ only by the build path embedded in them. On the phone,
the rebuilt runtime gave the same transcripts and translations as the deployed one (21 of 21 utterances).

## Rooted install (with the USB button box)

```sh
./build.sh && ./install.sh      # or: ./install.sh <adb-serial>
```

This pushes the runtime to `/data/local/tmp/s2st-qdc`, installs a boot hook and starts the supervisor. It starts
**mode 1 (English↔Vietnamese)** on its own at boot (`START_MODE=1` in `translator.conf`).

| Button (box) | Action |
|---|---|
| click button 1 / 2 / 3 | mode 1 = en↔vi, mode 2 = zh↔vi, mode 3 = ko↔vi |
| hold all three for 1 s | rest: the models are unloaded |
| hold button 1 / button 3 alone | volume down / up (while a mode is live) |

| LED | Meaning |
|---|---|
| solid N | mode N is live; speak |
| N blinking | loading (about 25 s the first time); switching modes afterwards is instant |
| all slow | phone too hot or still booting; it starts on its own when ready |
| one by one | failed; click again to retry |
| all fast | no answer from the phone |

Without the box (e.g. while the phone's USB port is used by the computer), `./esp.sh 1|2|3|rest|+|-` presses the
same buttons over adb; a box plugged in later works alongside. Stop / restart:

```sh
adb shell su -c "touch /data/local/tmp/s2st-qdc/translator.stop"        # stop, and stay stopped
adb shell su -c "rm -f /data/local/tmp/s2st-qdc/translator.stop /dev/translator_boot.pid; sh /data/adb/post-fs-data.d/translator.sh"
```

Logs (rooted install): `/data/local/tmp/translator.log` (supervisor), `/data/local/tmp/translator.jsonl`,
`/data/local/tmp/translator.run*.log`, `/data/local/tmp/esp.log`. Use either the app or the rooted install, not both
at once: each loads the full model set.

## Behaviour worth knowing

- **Latency:** the first translated sound comes about 1.2–1.8 s after you stop speaking. Long speech is
  translated in pieces at natural pauses, so it can start talking before you finish.
- **Language detection:** within the pair, the ASR's own language guess is checked against the script of what it
  wrote (Hangul, Chinese characters, Vietnamese letters); when they disagree, the script wins.
- **Noise:** a speech detector (Silero) drops sounds that are not speech, so background noise is not translated.
- **Heat:** the translator pauses itself when the NPU/CPU reach 85 °C (or Android reports severe heat), and
  restarts once cooled.
- **Privacy:** nothing leaves the phone. Audio is not stored.

## Measured quality (2026-11-13)

Simulated judge chain: source text → TTS → this pipeline → our translation spoken by TTS → judge STT → BLEU / COMET-22.
Scored on the organisers' Round 3 sample set, 5 directions, with three different judge STTs:

| | BLEU | COMET-22 |
|---|---|---|
| our translation text | 29.8 | 86.1 |
| after TTS + judge STT (Whisper-large-v3 / Qwen3-ASR base / Qwen3-ASR R7) | 26.6 / 26.9 / 27.9 | 82.6 / 83.2 / 83.3 |

(Measured before the language-detection
script check; it can only change utterances whose language was misdetected.)
