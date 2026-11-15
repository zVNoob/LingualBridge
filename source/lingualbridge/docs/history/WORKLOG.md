# AI-Translator — work log

> **Note (2026-10-28, repository migration):** this log was written in the original workspace. Paths have
> since moved: `asr4/` → `ASR/`, `s2st-bench/` → `harness/`, top-level `scripts/` → `harness/scripts/`. Probes, one-off
> test scripts, run logs and raw results were not carried over; their results and verdicts are in
> `ASR/README.md` and `harness/README.md`.

Last updated: 2026-10-14 (shipped artifact verified on noisy set, §12)

## Machines

| | This machine (training / benchmark) | Local machine (relabeling) |
|---|---|---|
| Host | training workstation (Legion R9000P) | second laptop (Legion R9000X) |
| GPU | RTX 5070 Ti Laptop, 12 GB | NVIDIA laptop dGPU, 8 GB — **currently detached** (see below) |
| Python | 3.14, packages user-wide (`~/.local`, `--break-system-packages`) | 3.10, packages user-wide (`~/.local`) |
| Project | `~/Projects/AI-Translator` (`~/AI-Translator` is a symlink to it) | `~/AI-Translator` |

Both machines share a phone hotspot. Large files are copied
between machines over the LAN where possible; downloads use cellular data.

---

## 1. Translator pipeline benchmark (this machine)

Pipeline: STT Qwen3-ASR-1.7B → MT Hy-MT2-7B Q6_K GGUF (llama.cpp) → TTS Piper.

### Environment set up

- `translator/` cloned here; `piper/` (binary 1.2.0 + 4 voices) copied from the local machine.
- `translator/models/Hy-MT2-7B-Q6_K.gguf` → symlink into the HF cache (`unsloth/Hy-MT2-7B-GGUF`).
- `~/AI-Translator` → `~/Projects/AI-Translator` symlink (pipeline paths are hardcoded).
- Installed user-wide: `llama-cpp-python` 0.3.36 **built with Vulkan** (no CUDA toolkit here),
  `onnxruntime-gpu` 1.31, `piper-tts` 1.8, `accelerate`, `librosa`, `soundfile`, `jiwer`,
  `scipy`, `sounddevice`, `sacrebleu`. `transformers` 5.17.0 and `torch` 2.14 were left as they were.
- Vulkan build inputs: headers in `/tmp/bench-deps/Vulkan-Headers` (temporary), NDK `glslc`,
  `~/.local/spirv-headers`.
- Original cloned results backed up to `translator/results/original_clone/`.

### Code changes (this machine's copy of `translator/` only)

- `pipeline.py`
  - STT runs on native transformers 5 (`Qwen/Qwen3-ASR-1.7B-hf`) through a small
    `Qwen3ASRNative` adapter with the same `transcribe()` interface. `qwen-asr` 0.0.6 needs
    transformers 4.57.6, which would break `asr4` (it uses transformers-5 classes).
  - `TORCH_DISABLE_NATIVE_JIT=1`: torch 2.14 otherwise JIT-compiles a Triton `bmm` kernel,
    which fails without Python dev headers.
- `pipeline_test.py`: `init_stt` delegates to `pipeline.init_stt`; the MT stage subprocess
  exits with `os._exit(0)` after writing results (llama.cpp's Vulkan backend segfaults during teardown).
- New `roundtrip_vram_test.py`: STT + MT + Piper (EN/ZH/VI on CUDA) all resident in VRAM.
  ONNX Runtime arenas shrink after each run, otherwise three voices overflow the ~1 GB headroom.
- New `fleurs_ko_test.py`: Korean round trip on real FLEURS speech, chrF against the human EN/ZH/VI references.

### Results

RTF = processing time / audio duration (lower is better).

**All models in VRAM at once** (`results/roundtrip_vram_results.json`):
10.9 GB loaded, 11.4 GB peak of 12.2 GB.

| | Total (s) | STT RTF | TTS RTF | Round-trip RTF | STT error | Keyword acc. |
|---|---|---|---|---|---|---|
| EN | 1.48 | 0.068 | 0.049 | 0.64 | 6.7% | 88% |
| ZH | 1.49 | 0.062 | 0.047 | 0.61 | 1.5% | 74% |
| KO* | 1.81 | 0.042 | 0.011 | 0.28 | 147% | 0% |
| VI | 1.37 | 0.088 | 0.051 | 0.74 | 13.0% | 81% |

**One model in VRAM at a time** (`results/pipeline_test_results.json`): average round trip 2.12 s,
vs 3.85 s on the local machine's 8 GB GPU.

**Korean on real speech** (FLEURS ko_kr test, 10 sentences, `results/fleurs_ko_results.json`):
STT CER **3.0%**, round-trip RTF 0.24, 2.17 s average. MT chrF (from STT / from true transcript):
EN 50.0 / 55.9, ZH 29.5 / 31.0, VI 48.1 / 50.1.

\* The Korean rows in the first table are invalid: see issue 1 below.

### Issues found (they affect the local machine too)

1. **Korean Piper voice is broken.** `ko_KR-kss-medium.onnx.json` uses `phoneme_type: "pygoruut"`,
   which Piper 1.2's C++ binary doesn't support; it silently falls back to espeak and produces
   garbled speech. That garbled audio, not the STT model, explains the 147–166% "STT error".
   Real Korean speech gets 3.0% CER.
2. **"English" translations sometimes come out in French.** `translate()` sends the language
   code ("Translate … into en") instead of the name. 3 of 10 KO→EN and several ZH/VI→EN outputs
   were French. Fix: pass full language names.

---

## 2. ASR fine-tuning setup (`asr4/`, this machine)

Goal: specialize Qwen3-ASR-1.7B for EN/VI/ZH/KO with English code-switching, audio tower frozen.

### Added packages

`peft` 0.21.2, `bitsandbytes` 0.50.2 (8-bit AdamW verified on this GPU), `tensorboard` 2.21,
`datasets` 5.1.

### Data

`scripts/prepare_fleurs.py` downloads Google FLEURS for the 4 languages, stores 16-bit PCM WAVs, and
writes manifests in asr4's JSONL format:
`{"audio", "text", "lang", "duration", "source", "id"}`.

| | train | dev | test |
|---|---|---|---|
| en | 2602 | 394 | 647 |
| zh | 3246 | 409 | 945 |
| ko | 2307 | 226 | 382 |
| vi | 2994 | 361 | 857 |

Stored in `data/fleurs/` (5.2 GB). FLEURS reuses sentences across speakers, so keep dev/test for evaluation only.

### Trainer

- `src/train_asr.py` + `configs/ft-1.7B-4lang.json`
- Model: native `Qwen3ASRForConditionalGeneration` (2.04B params: audio tower 314M, projector 3M,
  decoder 1.72B incl. 311M tied embeddings).
- Frozen: audio tower (also kept in eval mode) and the tied embeddings/lm_head.
- Supervised target: `language <Name><asr_text><text><|im_end|>`. Labels are located per row
  and padding is left, so loss logits are computed only for the answer tail (`logits_to_keep`).
  The built-in loss computed 152k-vocab logits over every audio position and ran out of memory.
- Eval: WER (en/vi) / CER (zh/ko), language-ID accuracy and escape rate per language.
  Logs go to `runs/<name>/eval.jsonl` and TensorBoard (`runs/<name>/tb`).
- Methods:
  - `lora` (default): r=32 on all decoder linears, projector trained. LoRA runs merge at the end into `runs/<name>/merged`.
  - `full`: decoder weights with paged 8-bit AdamW (bf16 weights, no fp32 master copy).

Smoke tests (FLEURS dev as train):

| Method | Trainable | Batch | Peak VRAM | Notes |
|---|---|---|---|---|
| lora | 38.0M | 8 | 9.04 GiB | 10 steps, loss 0.30 → 0.19; eval and merge OK (`runs/smoke-lora`) |
| full | 1412.6M | 4 | 8.24 GiB | 4 steps OK |
| full | 1412.6M | 2 | 7.28 GiB | |

```bash
cd ~/Projects/AI-Translator/asr4
python3 src/train_asr.py --config configs/ft-1.7B-4lang.json --eval-only    # baseline
python3 src/train_asr.py --config configs/ft-1.7B-4lang.json                # LoRA, 2 epochs
python3 src/train_asr.py --config configs/ft-1.7B-4lang.json --method full --lr 1e-5 --batch-size 4 --grad-accum 8
```

### Vocab trimming (`scripts/trim_vocab.py`)

> ⚠️ **Superseded by §4 below.** The min-count 20 + script-filter run recorded here
> was rejected: it changed 26/100 base transcriptions before any fine-tuning. The
> shipped trim uses `--mode coverage`, which is transcript-equivalent (99.88%).
> Kept for history.

Produces one loadable checkpoint. The tokenizer, embeddings (tied lm_head), `config.json` and
`generation_config.json` ids are all remapped, and `keep_ids.json` maps each new id to its original id.

Keep-set:
- tokens used by the training transcripts (always kept)
- tokens with count ≥ `--min-count` on a 20M-char-per-language Wikipedia sample, restricted
  to characters from the 4 languages' scripts (Latin incl. Vietnamese, Hangul, Han, punctuation/symbols)
- the single-char token of every in-script character seen
- the 256-char byte alphabet, digits/punctuation, `language <Name><asr_text>` format tokens, all specials
- the BPE merge closure

Size by `--min-count`: 1 → 89.6k, 2 → 83.1k, 5 → 72.7k, 10 → 63.2k, 20 → 53.0k, 50 → 42.0k.

| Run | Vocab | Segmentation identical (wiki en/vi/ko/zh) | FLEURS dev transcripts identical to base | Foreign scripts |
|---|---|---|---|---|
| min-count 2, no script filter | 85.4k (56%) | 98.1 / 99.0 / 99.4 / 99.0% | 100/100 | still partly spellable |
| **min-count 20 + script filter** (current, `weights/qwen3-asr-1.7B-4lang-trim`, 3.5 GB) | 53.0k (35%) | 48.6 / 82.6 / 91.8 / 80.8% | 74/100 | byte-spelled only (e.g. Japanese 0.40 → 2.20 tokens/char) |

Training transcripts tokenize 100% identically in both runs.

**Open decision:** min-count 20 changes 26/100 base transcriptions before any fine-tuning: number
formatting (108 → 백팔), punctuation, a few words (升学 → 深学). English is affected most (48.6%
identical segmentation). Fine-tuning will adapt to the new vocab, but a lower threshold
(e.g. 5 → 72.7k) keeps more of the base behavior. Next step was to identify exactly which dropped
tokens the base model generates on FLEURS dev before choosing.

```bash
python3 scripts/trim_vocab.py --min-count 20 --out weights/qwen3-asr-1.7B-4lang-trim --corpus "data/fleurs/*_train.jsonl"
python3 scripts/trim_vocab.py --out /tmp/x --corpus "data/fleurs/*_train.jsonl" --sweep-only   # sizes only
```

To train on the trimmed model, set `base.model_id` in the config to
`weights/qwen3-asr-1.7B-4lang-trim` (absolute path).

---

## 3. Relabeling / self-distillation setup (local machine) — in progress

Plan: relabel weakly labeled and unlabeled audio by agreement between teachers, and later use the
fine-tuned student (from this machine) as a teacher too.

Done so far on the local machine:
- `transformers` upgraded user-wide to **5.17.0** (huggingface_hub 1.33, tokenizers 0.23).
  ⚠️ `qwen-asr` 0.0.6 (used by the local `translator/pipeline.py`) no longer works until the local
  pipeline is ported to the native model, as was done on this machine.
- `silero-vad` 6.2.3 installed (segments long unlabeled audio).
- `Qwen/Qwen3-ForcedAligner-0.6B-hf` downloaded (checks weak labels against audio).
- Teachers already cached: Qwen3-ASR-1.7B (qwen-asr format), faster-whisper large-v3, Cohere Transcribe.
- Copying `Qwen/Qwen3-ASR-1.7B-hf` from this machine over the LAN (was in progress).

Blocker: the local NVIDIA GPU dropped off the driver at 2026-10-09 22:32 (kernel: "Attempting to
remove device 0000:01:00.0 with non-zero usage count"). It needs a reboot or a Legion GPU-mode
change before any GPU work there.

---

---

## 4. Vocab trim v2 — `coverage` mode (supersedes §2)

`scripts/trim_vocab.py --mode coverage`: keep **every in-script token**, drop only out-of-script
(emoji, Khmer, Cyrillic, Bulgarian). 152k → **131,896 rows (86.8%)**.

| | value |
|---|---|
| Transcript equivalence vs base | **99.88%** |
| Checkpoint | `weights/qwen3-asr-1.7B-4lang-trim-coverage` |
| Base checkpoint | `weights/base-1.7B-orig` (3.9 GB, sha256 in `weights/versions.json`) |

Frequency trim (`--min-count`) **failed twice** — 76–80 of 800 REAL regressions both times.
Coverage mode is accepted because it is gated on transcript equivalence, not on count.

**Embeddings frozen after the trim.** The lm_head is tied, and every surviving row is an original
pretrained row, so freezing makes the 99.88% equivalence hold by construction rather than by luck.

Emission dumps (built to cover the tokens the model actually *emits*, not just reference text):
`data/base_emissions_{train,test}.jsonl` — 11,134 / 2,823.

```bash
python3 scripts/trim_vocab.py --mode coverage --emissions data/base_emissions_train.jsonl \
  --out weights/qwen3-asr-1.7B-4lang-trim-coverage --min-equivalent 0.99
```

---

## 5. Baseline and fine-tuning arms

**Baseline** (`runs/ab-ref`, trimmed BF16, FLEURS test): en 3.80 WER, vi 5.96 WER,
ko 4.48 CER, zh 7.28 CER, escape rate 0, RTF 0.015. **zh LID 86.1 was the only defect.**

Pre-registered gate: no language worse than reference by more than 0.5.

| Arm | mean | Result |
|---|---|---|
| A — LoRA | 5.78 | **FAIL** ko +0.70, vi +1.04 |
| B — full FT | 5.47 (best 5.34 @ step 525) | **FAIL** ko +0.59 |
| A + VietSuperSpeech | 5.54 | **FAIL** ko +0.98, vi +0.56 (vi 7.00→6.52, zh 6.79→6.14) |

**All three arms pushed zh LID 86.1 → 100 by step 175 and held it** — the one robust win.

Every arm fails on **ko**, which also has the least data (2,307 utts, 1,347 unique sentences).
Root cause still undiagnosed.

### Trainer changes

- **`CpuFp32Master`** — fp32 master weights + fp32 AdamW in host RAM (~15.8 GiB), for
  `method: full`. Subclasses `torch.optim.Optimizer` because torch 2.14 schedulers require it.
- Tolerant `per_device_batch_size` / `per_device_train_batch_size` aliasing.
- `src/q4k_fakequant.py` — Q4_K / Q4_0 fake-quant with straight-through estimator.
  Validated: Q4_K 22.1 dB SNR, `bits_per_weight()` 4.5.

### VietSuperSpeech

245 h, 60,656 + 6,749 utterances, 100% audio coverage. **Labels unusable as-is** — they come from a
Zipformer-30M. Scoring the base model against those labels gives 25.06 WER, LID 78.6, escape 0.5.
The audio is fine; the text is not.

### Pipeline bug

`translator/pipeline.py` `LANG_MAP` was an identity map (2 bugs, 1 root cause) — the same class of
language-name bug as issue 2 in §1.

---

## 6. GGUF export and quantization

`llama-quantize` built. The converted text GGUF holds **310 tensors**, `blk.*` / `token_embd` only —
**no audio tensors**.

| text GGUF | size |
|---|---|
| `trim-Q4_K_M.gguf` | **1.073 GB** |
| `trim-Q6_K.gguf` | 1.383 GB |
| `trim-Q8_0.gguf` | 1.790 GB |
| `trim-F16.gguf` | 3.360 GB |

- `use_more_bits` promotes `attn_v` and `ffn_down` to Q6_K on **50% of layers** (n=28:
  `i<3 || i>=24 || (i-3)%3==2`). Real Q4_K_M mix is 677 MB Q4_K + 390 MB Q6_K — half the tensors,
  not the few originally estimated.
- The audio conv stack is **never quantized** at any ftype (F16, ~24 MB floor).
- **`Q8_K_M` does not exist** in llama.cpp — only `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`.
- `convert_hf_to_gguf.py` needs `sentencepiece` installed.

### mmproj — no conversion needed

`mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` (355.7 MB, official ggml-org) is reused as-is. It contains
394 `a.*` audio-tower tensors + 4 `mm.*`, **zero vocab keys and zero text-decoder tensors**, so the
vocab trim cannot affect it. Breakdown: 324.2 MB Q8_0 + 24.0 MB F16 conv + 7.4 MB F32 position emb.

**Shipped artifact: 1.073 + 0.356 = 1.43 GB** (vs 3.72 GB for F16 + tower) — **2.60x**.

---

## 7. Measured quantization cost

New tooling: `scripts/eval_gguf_server.py` (threaded, per-line checkpointed, `--resume`) and
`scripts/score_hyps.py` (paired scorer, any two hypothesis files).

The BF16 reference was already on disk — `data/base_emissions_test.jsonl` holds 2,823 per-utterance
hypotheses with LID. Verified it reproduces the published baseline (3.82/6.08/4.47/7.32, LID 86.3),
which made a paired comparison free.

**Segment 1 — llama.cpp runtime, precision unchanged** (BF16-HF → F16-GGUF):
en +0.08, vi −0.24, ko +0.02, **zh −0.93**, mean **−0.27**, LID 96.6 → **100.0**.

**Segment 2 — quantization only** (F16-GGUF → Q4_K_M):
en +0.33, vi +0.61, ko +0.24, zh +0.37, mean **+0.39**, LID unchanged.

Two segments were necessary. The first comparison available changed precision *and* runtime at once
and reported **+0.11**, which looked fine — it nets a backend gain against a quantization loss.
**The real cost is +0.39, i.e. that number under-reported it by 3.5x**, and on it alone QAT would
have looked unnecessary.

- The zh LID fix is **entirely the llama.cpp backend**. All 129 zh utterances that BF16-HF labelled
  `English` are labelled `Chinese` by both GGUFs. It was a *labelling* defect, not a recognition
  one — transcripts were correct, punctuation was Latin. Do not cite it as "Chinese got better".
- Q4_K_M's +0.39 is positive on **all four** languages — the signature of weight-precision damage
  rather than a data artifact. For reference, handy-computer's published Q4_K_M cost on LibriSpeech
  clean is +0.19 WER; ASR is more quantization-sensitive than chat.
- Full write-up: `asr4/RESULTS-quantization.md`.

### Two caveats that matter more than the numbers

1. **Everything above was measured on CPU (`-ngl 0`).** Deployment is Vulkan on Adreno 750.
   Q4_K_M is a *mixed* quantization (Q4_K + Q6_K in the same model), those take different kernels,
   and Vulkan fp16 accumulation differs from x86. The +0.39 is not yet validated on the target.
2. **No realistic audio exists.** FLEURS is clean read speech and is saturated. That is the same set
   that could not separate LoRA (5.78) from full-FT (5.47), and that let three arms through review
   while every one of them regressed ko.

---

## 8. llama.cpp bugs found (this checkout predates Qwen3-ASR)

All uncommitted, all worth reporting upstream. Backups in `/tmp/opencode/*.bak*`.

| # | File | Issue |
|---|---|---|
| 1 | `conversion/base.py` | Tokenizer probe-hash rejects **any** trimmed vocab — probe byte-spells 180→247 tokens; trimmed hash `6a589f93…5d31` → `res = "qwen2"`. Bites on every re-trim. |
| 2 | `conversion/qwen3vl.py` | `rope.dimension_sections` never written by `Qwen3VLTextModel`, but the QWEN3VL loader requires exactly 4 entries. |
| 3 | `conversion/qwen3vl.py` | `get_audio_config` requires `thinker_config`; Qwen3-ASR has `audio_config` top-level. Breaks `--mmproj` on the **stock** model. |
| 4 | `conversion/qwen3vl.py` | `model.audio_tower.conv2d1.bias` unmapped (local only, likely downstream of #3). |
| 5 | `conversion/qwen3vl.py` | `tokenizer.chat_template` **overwritten** with the generic Qwen fallback — the real ASR template is written first, then clobbered with only a `Duplicated key name` warning. Stored template has no audio or `asr_text` handling. |

**Operational consequence of #5:** the evaluation worked only because `llama-server`'s multimodal
handler inserts audio tokens itself and bypasses the template. The edge layer must send the prompt
explicitly and must **not** rely on the GGUF's stored template, or zh LID silently regresses 100 → 86.

`llama-cli` also crashes JSON-serializing valid output (`invalid UTF-8 byte at index 24`). The server
path is unaffected, so this is CLI-only.

---

## 9. Evaluation data acquisition (2026-10-11/12)

The gap driving all of this: **every metric so far is studio read speech.** FLEURS and Common Voice
are both sentence-read; VietSuperSpeech is TTS. For a live translator that is the dominant untested
risk, larger than the +0.39 quantization gap.

### Common Voice (`scripts/prepare_commonvoice.py`)

Source `fsicoli/common_voice_22_0`. Audio ships as `{lang}_{split}_0.tar` containing loose mp3s plus
TSV metadata; mp3 bytes stream from the tar into ffmpeg over stdin, so the 20 GB of mp3 is never
written to disk twice. Result: **69,034 clips / 97.66 h**, all 16 kHz mono PCM_16, 0 errors.

**The official CV split sizes are wildly uneven across our languages:**

| lang | CV official train | FLEURS train | net |
|---|---|---|---|
| ko | 0.91 h | 6.93 h | **-6.0 h** |
| vi | 2.65 h | 9.20 h | -6.6 h (recovered via `other`) |
| **zh-CN** | **42.43 h** | ~10 h | **+32 h** |

CV's `other` split holds most of the volume (ko 5.35 h, vi 9.22 h, zh 757 h raw). Because CV splits
by **sentence**, `other` can contain sentences that also appear in dev/test, so training on it raw
leaks the eval set. `--exclude-split-sentences` (default on) drops those: **vi 3,949 of 12,568 rows
(31%)** and zh `other` 757 h → 462 h (39%) were removed. Keep this on.

Conclusion: **Common Voice is a zh resource, not a ko one.** Do not train on CV ko — it costs hours
and buys nothing. Use CV dev/test (ko 472, vi 1,367, zh 10,635) as independent eval, and take
`vi/other` as training bonus. zh `other` was deliberately left unconverted (462 h ≈ 53 GB).

### KsponSpeech (`scripts/prepare_ksponspeech.py`) — the important one

**74,608 utterances / 116.51 h of spontaneous conversational Korean**, from
`DragonLine/ksponspeech` (raw 16 kHz WAV in parquet, pre-split, ungated). Two-speaker conversation
from 2,000 native speakers, with real disfluencies and overlap. Durations p05 1.4 s / median 4.2 s /
p95 14.9 s / max 31 s.

This is the first genuinely out-of-distribution eval set in the project. Transcripts carry leading
filler/noise annotations (`음/`, `o/`), stripped on ingest — the Hangul range must cover precomposed
syllables (U+AC00–D7A3), not just compatibility jamo, or `음/` slips through and taxes every such
utterance with CER the model can never emit.

Notably `cheulyop/ksponspeech` on HF is only a loader script requiring AIHub credentials;
`DragonLine/ksponspeech` carries the audio with no gate. License is undeclared on the mirror —
acceptable for prototype/challenge use, **not** cleared for product distribution.

### MUSAN

`data/musan/` — 930 noise (687 MB), 660 music (4.6 GB), 426 speech (6.5 GB), all 16 kHz, 11.09 GB
tar verified and extracted. For SNR sweeps on all four languages.

### Downloads: OpenSLR is the bottleneck, not the link

MUSAN from openslr.org ran at **0.18 MB/s** (~16 h remaining). Mirror speeds: www 0.47,
trmal 0.53, elda 0.04, hk/us unreachable. The limit was **per-connection**, not total bandwidth —
8 parallel range requests gave 2.56 MB/s aggregate, so `aria2c -c -x16` finished it in ~2 h.
For reference HF served 8.5 MB/s on the same connection.

### HuggingFace cache: Xet blobs are not in the dataset directory

`rm -rf datasets--fsicoli--common_voice_22_0` freed almost nothing. Newer `huggingface_hub` (Xet)
writes blobs to a shared top-level `hub/blobs/` keyed by **Xet hashes, not git-LFS sha256** — so
deleting the dataset dir orphans the data. Cleanup required walking every `snapshots/` dir to build
the referenced set, then deleting only unreferenced recent blobs: **19.66 GiB** recovered.

Two traps: LFS-oid matching finds nothing (wrong hash space), and a `glob`-based reference scan
undercounted references as 69 instead of 118,252 — which would have deleted 94 GB of live model
data, including `gemma-4-E2B-it-GGUF` that the image-reader MCP depends on. Use `os.walk` over all
`snapshots/` and resolve every symlink before touching `hub/blobs/`.

### Disk: generating data inside an OpenCode session doubles it

Writing ~100k WAVs inside the session filled **107 GB** in `~/.local/share/opencode/snapshot/<session>/`
— real copies, not hardlinks. Snapshot removed, 106.93 GiB reclaimed (52 → 159 GB free, 68%).
**Generate bulk corpora outside the session, or expect to pay for them twice.**

---

## 10. QAT probe — first arm to pass the gate (2026-10-12)

### What changed in the hypothesis

Every arm in §5 regressed ko, and every one trained on **read speech only**. VietSuperSpeech is
Vietnamese-only, so **Korean never received a single noisy or conversational utterance in any run** —
while vi got VSS and zh benefited from cross-lingual transfer. Measured median SNR: VSS 27.7 dB vs
FLEURS 40.2 and KsponSpeech 39.2, confirming VSS is the noisiest corpus here. Revised diagnosis: ko's
failure was a **data** problem, not a method problem.

### Design

QAT = full FT with Q4_K fake-quant in the forward pass, 600 steps, `cpu_fp32_master` (~15.8 GiB host
RAM). Train = FLEURS 4-lang + **12,000 KsponSpeech `valid`** (18.84 h); ko ends up 62% of utterances.
Kspon `test` held out. Gate: conversational CER must fall **and** no FLEURS language regress >0.5.

### QAT must mirror Q4_K_M, and getting that wrong breaks the model

Read tensor types out of the actual artifact (`trim-Q4_K_M.gguf`): `attn_v` and `ffn_down` are
**Q6_K on 14 of 28 layers** (`use_more_bits: i<n/8 || i>=7n/8 || (i-n/8)%3==2`), everything else Q4_K,
`token_embd` Q6_K. Faking all 28 at Q4_K applies distortion the deployed model does not have — the
step-0 control showed **vi 13.12 WER with 4.3% escape** versus a real +0.61.

Added `_fake_quant_q6_k` (256-element blocks, int8 scales). First implementation was wrong:

```python
scale = (mx - mn) / 254.0                            # sized for [0,254]
q = torch.round((x - mn) / scale).clamp_(-128, 127)   # clamped to [-128,127]
```

The upper half of every block saturated → **2.7 dB SNR, 87x the error of Q4_K**, and the model emitted
multilingual garbage with no EOS. Fixed to symmetric `amax/127` → **42.8 dB, 0.009x error**. The
invariant that caught it: *a 6-bit format cannot have more error than a 4-bit one.*

That bug also explained a mystery slowness — the broken model never emitted EOS, so every utterance
ran to the full 256-token cap. Real cost is 0.66 s/step for training; eval (autoregressive) is ~13x
more expensive per utterance.

### Result — step 0 (calibrated control) -> step 600, FLEURS read

| lang | step 0 | step 400 | step 600 | delta | LID |
|---|---|---|---|---|---|
| en | 4.09 | 3.68 | 3.85 | -0.24 | 99.7 -> **100** |
| ko | 4.88 | 4.94 | 4.86 | -0.02 | 100 -> 100 |
| vi | 6.97 | 6.73 | 6.87 | -0.10 | 100 -> 100 |
| **zh** | **8.09** | 4.81 | **4.67** | **-3.42** | **72.7 -> 100** |
| mean | 6.01 | 5.04 | 5.06 | -0.95 | |

**Conversational Korean (Kspon test, 5,000): 13.99 -> 11.05 CER, LID 97.4 -> 100.0.**

**PASS on both gate conditions.** The hypothesis is confirmed sharply: ko on *read* speech is flat
(-0.02) while ko on *conversational* speech drops 2.94 — the gain lands precisely where predicted.
zh LID 72.7 -> 100: fake-quant was wounding zh language ID badly (below even the 86.1 bf16 baseline)
and training repaired it.

### Verification through the real artifact

`runs/qat-ko-conv/final` -> F16 -> Q4_K_M (1.073 GB), paired on identical utterances:

| leg | FLEURS en/ko/vi/zh | conv. ko (5k) | LID |
|---|---|---|---|
| base, untrained | 3.80 / 4.48 / 5.96 / 7.28 | 13.99 | zh 86.1 |
| QAT PyTorch fake-quant | 3.85 / 4.86 / 6.87 / 4.67 | 11.05 | 100 |
| QAT Q4_K_M, llama.cpp **CPU** | 3.82 / 5.00 / 6.41 / 5.93 | 11.47 | 100 |
| **QAT Q4_K_M, llama.cpp Vulkan** | **3.75 / 4.86 / 6.50 / 5.41** | **11.48** | 100 |

**CPU vs Vulkan paired on 1,882 utterances: every delta within +/-0.14**, conversational Korean
matching to 0.01. The Q4_K_M mixed quantization is numerically stable across backends. Vulkan did
5,000 utterances in 16 min vs 29 min on CPU (~1.8x).

**Shippable: 1.43 GB** (1.073 text + 0.356 audio tower).

Outstanding caveats:
- **Adreno 750 still unverified.** CPU/Vulkan agreement on NVIDIA does not imply agreement with
  Qualcomm's driver. Narrowed, not closed.
- **zh is +0.74 against the fake-quant target** (5.41 vs 4.67), consistent across both backends, so
  the gap is against *my approximate Q6_K*, not the artifact. Harmless for shipping (5.41 << 7.28) but
  unexplained.
- The fake-quant is optimistic by **+0.42 CER** on conversational Korean.

**Checkpoint choice: step 600 (`final`), not step 400.** Step 400 had the marginally better FLEURS
mean (5.04 vs 5.06) which initially looked like the better pick, but scored **11.74 vs 11.05** on
conversational Korean (paired, 5,000 utterances) — a 0.69 gap on the metric that actually reflects
deployment. `final` is also the artifact already verified on CPU and Vulkan, so shipping it closes the
loop with no re-verification needed.

### Bug #5 confirmed reproducible

The checkpoint ships a correct `chat_template.jinja` (with `audio_start`), but conversion writes it
then **overwrites it with the generic fallback**, warning only `Duplicated key name`. Reproduced on
both the base and the QAT checkpoint. Harmless for these evals because `llama-server`'s multimodal
handler bypasses the template — **but that is a property of how it is called here, not a guarantee.
The Kotlin layer must send the prompt explicitly.**

### Checkpoints are not loadable standalone

`runs/qat-ko-conv/checkpoint-400/` saved only `config.json`, `generation_config.json`,
`model.safetensors`. The tokenizer/processor files (`tokenizer.json`, `tokenizer_config.json`,
`processor_config.json`, `chat_template.jinja`, `keep_ids.json`) were not written, so
`AutoProcessor.from_pretrained(checkpoint)` fails outright. Copied from the base to score it. Worth
fixing in the trainer's save path — a checkpoint you cannot load without knowing where the tokenizer
lives is a trap.

---

## 11. Round 2 — MUSAN noise injection (NEGATIVE RESULT, round 1 still ships)

### Hypothesis

Round 1 moved conversational ko 13.99 → 11.05 but left en −0.24, vi −0.10 and **ko-read −0.02 flat**
— precisely the languages that received no new audio. So: give all four MUSAN-noised audio, and keep
clean FLEURS in the mix as a rehearsal term so original ability is preserved.

`scripts/inject_musan_noise.py` mixes MUSAN (2,016 clips: 930 noise / 660 music / 426 speech) under
FLEURS train at SNR sampled per utterance from {20, 10, 5} dB — one pass rather than three copies, so
file count and epoch cost stay flat while difficulty still varies. Verified: achieved SNR 20.00/10.00/
5.00, 11,149 files, zero failures.

Mix: 11,149 clean + 11,149 noised + 12,000 Kspon valid = 34,284 utterances. **ko fell 62% → 48%.**
900 steps, eval at 300/600/900. Conversational Korean deliberately **not** noised — MUSAN speech is
read-over-read, not two people interrupting, and Kspon already has genuine overlap.

### The measurement gap I created, and closed

Every round-2 metric was **clean** FLEURS. Training on noise while evaluating only on clean audio can
show the cost but is structurally incapable of showing the benefit. Built `data/fleurs_noised_test/`
afterwards and scored base / round 1 / round 2 on **identical** noisy audio.

### Clean FLEURS (200/lang) — the cost side

| lang | step 0 | 300 | 600 | 900 |
|---|---|---|---|---|
| en | 4.18 | 4.27 | 4.16 | 4.30 |
| ko | 4.19 | 4.61 | 4.39 | 4.72 |
| vi | 6.30 | 6.40 | 5.94 | 5.92 |
| zh | 8.06 | 4.98 | 5.58 | 5.86 |
| mean | 5.68 | 5.07 | 5.02 | 5.20 |

zh peaked at step 300 then degraded; ko-read worsened monotonically. Conversational ko held:
11.05 → 11.04.

### Noisy FLEURS (2,823 paired, identical audio) — the decisive comparison

| lang | base | **round 1** | round 2 | r2 − r1 |
|---|---|---|---|---|
| en | 5.32 | **4.64** | 4.76 | +0.12 |
| ko | 7.32 | **5.19** | 5.67 | **+0.48** |
| vi | 9.79 | **8.33** | 8.65 | +0.32 |
| zh | 12.94 | 6.48 | **6.43** | −0.05 |
| **mean** | **8.84** | **6.16** | 6.38 | **+0.22** |
| LID | 92.4 | 100.0 | 100.0 | 0 |

**Round 2 is worse on 3 of 4 languages. Round 1 ships.**

### What this actually showed

**Round 1 already had the robustness round 2 was trying to add.** It never saw MUSAN, yet cut noisy
mean error 8.84 → 6.16 and took LID 92.4 → 100. Conversational audio was the active ingredient; the
hypothesis about which component mattered was wrong, and measuring it properly caught that before it
reached an artifact.

Likely cause of the loss is **dilution**: ko went 62% → 48%, and ko-noisy is the largest regression
(+0.48). zh — the least diluted — was the only language to improve. Secondary possibility is that
real interference beats synthetic: Kspon's noise is two people overlapping and interrupting in a real
room, whereas MUSAN is read speech under a noise bed at a fixed RMS-relative SNR.

Also note what the noisy eval set was worth: on clean FLEURS round 1 looked like a modest win; on
noisy audio it is the difference between degrading to 8.84 and holding at 6.16.

### Trainer save bug, hit twice

`runs/qat-noise/checkpoint-600/` and `runs/qat-ko-conv/checkpoint-400/` both saved only `config.json`,
`generation_config.json`, `model.safetensors` — **no tokenizer or processor files** — so
`AutoProcessor.from_pretrained(checkpoint)` fails outright. Copied from the base both times. Should be
fixed in the save path.

---

## 12. Shipped artifact on noisy audio (2026-10-14)

### What was missing

Round 1's headline robustness win (noisy mean 8.84 → 6.16) was measured with the HF
PyTorch text models via `dump_base_transcripts.py`. The thing that actually ships
is the 1.43 GB `qat-Q4_K_M.gguf` + mmproj, and it had never been scored on noisy
audio. So the robustness claim was about a model variant, not the artifact.

### Method

`scripts/verify_qat_noisy.sh` — Vulkan server on the shipped GGUF, evaluated on
`data/fleurs_noised_test/*_test.jsonl` (2,823 utts), restricted with
`--only-audio-from data/noisy_base.jsonl` to exactly the utterances the base /
round-1 / round-2 HF runs covered. All comparisons paired on identical audio.

### Results

**Shipped GGUF vs base HF PyTorch** (does the artifact retain round 1's win?):

| lang | base | shipped | delta |
|---|---|---|---|
| en | 5.32 | 5.37 | +0.05 |
| zh | 12.94 | 6.52 | **−6.42** |
| ko | 7.32 | 5.46 | **−1.86** |
| vi | 9.79 | 8.32 | **−1.47** |
| **mean** | **8.84** | **6.42** | **−2.42** |
| LID | 92.4 | **100.0** | +7.6 |

**Shipped GGUF vs round-1 HF PyTorch** (quantization cost on noisy audio):

| lang | round-1 HF | shipped | delta |
|---|---|---|---|
| en | 4.64 | 5.37 | +0.73 |
| zh | 6.48 | 6.52 | +0.04 |
| ko | 5.19 | 5.46 | +0.27 |
| vi | 8.33 | 8.32 | −0.01 |
| **mean** | **6.16** | **6.38** | **+0.22** |

### What this shows

**The shipped artifact retains round 1's robustness win.** Noisy mean drops 8.84 → 6.42
and LID goes 92.4 → 100. The win is in the artifact, not just the PyTorch variant.

**The quantization cost on noisy audio (+0.22) is less than on clean audio (+0.39).**
This is the opposite of the expected direction — noisy audio is already hard enough
that the marginal damage from Q4_K_M is smaller. The clean-audio +0.39 was the
pessimistic estimate.

**English is the most quantization-sensitive on noise (+0.73).** On clean FLEURS it
was +0.33; on noisy it more than doubles. zh/ko/vi are all within ±0.27. If English
noisy performance matters, Q4_K_M is the cost; Q6_K would close most of it.

**The shipped 1.43 GB artifact is validated on both clean and noisy real audio,
on CPU and Vulkan.** The only remaining verification gap is the Adreno 750 itself.

---

## Process notes

Six failures worth not repeating:

- **`pgrep -f <script>` matched the searching shell's own command line** and reported a dead eval
  run as alive for 3.4 h. Use `ps -eo pid,cmd | grep "[s]cript_name"`, or match the interpreter
  (`[p]ython3 src/train_asr.py`). Bit this three times, including once when it made a bash wrapper
  look like a busy training process.
- Eval metrics were computed in RAM and written only at the end. A signal kill lost everything. Now
  every hypothesis is flushed and `fsync`ed per line, and `--resume` picks up the remainder.
- The first client was serial and used 1 of the server's 4 slots. Threading halved the runtime.
- **Estimated dataset value from download size instead of counting rows**, and got it backwards
  twice (CV ko *halves* ko data; zh-CN is +32 h, not "the weakest item").
- **Three paired comparisons silently lost sample size.** Two independently sampled subsets of the
  same corpus intersected on only 260 of 2,000 utterances — twice — and `--limit` was silently
  ignored in FLEURS split mode. Fixed with `--only-audio-from`, which derives the subset from one
  side instead of sampling twice. A 260-row delta is indistinguishable from zero.
- **`GGML_VK_VISIBLE_DEVICES` takes an index, not a display name.** Passing `Vulkan1` filtered out
  every device; llama.cpp fell back to CPU with only `warning: no usable GPU found` and served
  `{"status":"ok"}` throughout, so ~10 min of CPU numbers got labelled Vulkan. Caught by checking
  `nvidia-smi`, not the health endpoint. **Confirm GPU utilisation; never infer it from a successful
  request.**

Also: `convert_hf_to_gguf.py` needs `sentencepiece`; `Q8_K_M` does not exist in llama.cpp; torch 2.14
needs `TORCH_DISABLE_NATIVE_JIT=1` or Triton fails to JIT a `bmm` kernel without Python headers; this
llama.cpp checkout is CPU-only unless rebuilt with `GGML_VULKAN=ON` against `~/.local/vulkan-sdk`.

---

## §12 — On-device measurement, Adreno 830 via OpenCL (2026-10-15)

First RTF/accuracy measurement run entirely on-device, inside a Python chroot, with
nothing else touching the device. Supersedes the §8 figures of RTF 0.021 / 69 ms median,
which **do not reproduce** and appear to have been a concurrent-slot aggregate mislabelled
as serial per-utterance latency.

### Accuracy — matches host, LID perfect

| corpus | lang | n | metric | device | baseline | delta |
|---|---|---|---|---|---|---|
| FLEURS | en | 150 | WER | 3.28 | 3.80 | -0.52 |
| FLEURS | zh | 150 | CER | 5.81 | 7.28 | -1.47 |
| FLEURS | ko | 150 | CER | 5.52 | 4.48 | +1.04 |
| FLEURS | vi | 150 | WER | 6.55 | 5.96 | +0.59 |
| Kspon | ko | 300 | CER | 12.25 | - | - |

LID accuracy 100.0% on all four languages, 900/900 FLEURS + Kspon combined, fails=0.
ko/vi regress slightly against base, consistent with the known QAT trade.

### RTF — serial, one request at a time

| corpus | n | audio | RTF | x realtime | median | p90 | p95 |
|---|---|---|---|---|---|---|---|
| FLEURS | 600 | 1.92 h | **0.365** | 2.7x | 3.99 s | 6.43 s | 7.83 s |
| Kspon ko | 300 | 0.48 h | **0.594** | 1.7x | 2.60 s | 6.81 s | 8.91 s |
| Round3 (part) | 274 | 0.31 h | 0.571 | 1.8x | 2.04 s | 3.80 s | 4.32 s |

Round3 partial only (en 100, vi 174 of 920); its vi/ko references remain truncated
relative to audio per §11, so only the paired delta there is meaningful.

Read speech is faster than conversational speech (0.265 vs 0.42 for ko): Korean
generates more tokens per second of audio, and decode is the dominant cost.

**Conclusion: ~2.7x realtime, not 47x.** The pipeline budget for S2ST is MT-bound.

### Memory

llama-server RSS 406 MB idle, **6.3 GB after sustained inference** for a 1.43 GB model
(4.5x weights). The overhead is allocated during inference, not at load. With
Hy-MT2-7B Q6_K at 6.16 GB that is 12.5 GB of 15.1 GB total - co-residency is marginal,
and RTF<1 requires co-residency (unload/reload costs ~18 s per utterance).
Largest untested lever: server runs `-c 2048` with `n_parallel` auto (4 slots).

### Device is ephemeral

QDC instances rotate without warning. A session loss wiped the chroot, all test data and
every log; the next instance had a different pod id. Pull all results to host immediately.

### MT: Hy-MT2-7B-Q6_K on the Adreno (2026-10-15)

Model is `hunyuan-dense` architecture, not Qwen2 despite the unsloth packaging.
Present in both Android builds (`libllama.so`, not the `llama-server` executable).
Chat template uses `<|extra_N|>` as turn delimiters only; the prompt itself is a
plain instruction, no system prompt:

    Translate the following text into {target_lang}. Note that you should only
    output the translated result without any additional explanation:

    {source_text}

Model card sampling: temperature 0.7, top_p 0.6, top_k 20, repetition_penalty 1.05.

**Decode rate, serial, one request at a time:**

| stage | params | quant | ms/token |
|---|---|---|---|
| ASR | 1.7B | Q4_K_M | 53 |
| MT | 7B | Q6_K | **179** |

3.4x slower for a 4.1x parameter increase, i.e. the Adreno scales with weight
size as expected. This is a working GPU path, not a silent CPU fallback.

**Pipeline budget for a 10 s utterance:**

| stage | cost |
|---|---|
| ASR (conversational RTF 0.47) | ~4.7 s |
| MT (~50 out tokens x 179 ms) | ~9 s |
| TTS | ~1 s |
| **total** | **~14.7 s -> RTF ~1.5** |

**RTF < 1 is not reachable with the 7B.** Over budget by ~50%, not marginally.
MT expands English into more tokens than it consumes (Korean especially), so the
cost is driven by output length, not input audio duration.

Consequences: distilling MT to 2/3B is the deciding factor for whether S2ST
works on this device, not an optimisation. A 2/3B at ~2.5 GB should land near
65-70 ms/token, putting MT at ~3.5 s and the total near RTF 1.0 - still tight.

This also sets the bar for the Hexagon backend: below ~100 ms/token it is worth
real effort, above it is not. 6.16 GB of weights through a 3.5 GB mapping window
makes beating 179 ms/token unlikely.

### Slot count: -np 1 is a large win

| config | RSS | peak (VmHWM) | workload | RTF | median |
|---|---|---|---|---|---|
| 4 slots (default) | 8,449 MB | 8,477 MB | 1174 utts | 0.594 | 2.60 s |
| **-np 1** | **4,456 MB** | **4,457 MB** | **300 utts** | **0.470** | **2.06 s** |

47% less memory and 21% faster, identical accuracy (Kspon ko CER 12.25, LID 100),
and the -np 1 run did less work, so the comparison is conservative. `n_parallel`
defaults to -1 (auto), which derived 4 slots from `-c 2048`; `-np 1` also flips
`kv_unified` to false. Single slot is also the correct model for a single-user
speech device.

This makes co-residency viable: ASR 4.46 GB + MT 6.16 GB = 10.6 GB of 15.1 GB.

### llama.cpp Hexagon (NPU) backend

Builds for aarch64 Android alongside OpenCL, in a separate build dir
(`build-android-hex`) so the working OpenCL config was never perturbed. NDK r30
kept rather than the Snapdragon preset's r28b. Produces four DSP skels
(`libggml-htp-v{73,75,79,81}.so`, all `QUALCOMM DSP6` ELF) plus
`libggml-hexagon.so`. `computev81` matches Snapdragon 8 Elite.

Requires Hexagon SDK **6.6.0.0** (`docs/backend/snapdragon/CMakeUserPresets.json`
pins `HEXAGON_SDK_ROOT=/opt/hexagon/6.6.0.0`). Not 4.x, 5.x or LPAI - HMX
tensor-core support sets that floor.

Three environment traps:

1. `source ~/.bashrc` is a no-op in non-interactive bash (`case $- in *i*)`
   returns at line 6), so build scripts get no variables from it.
2. CMake reads `${HEXAGON_SDK_ROOT}` as a CMake variable, not an environment
   variable. The preset bridges with `"$env{...}"`; bypassing the preset requires
   explicit `-D`.
3. `PREBUILT_LIB_DIR` is mandatory (`android_aarch64`) - Qualcomm's
   `hexagon_fun.cmake` does `string(FIND ${PREBUILT_LIB_DIR} ...)` and errors
   when empty.
4. SDK packaging bug: `hexagon_fun.cmake` invokes `${proj-qaic_src}/bin/qaic` but
   the SDK ships it at `qaic/Ubuntu/qaic`. Needs
   `ln -s ../Ubuntu/qaic qaic/bin/qaic` or all four skel targets fail with
   error 127.

Note: `docs/backend/snapdragon/` ships `scripts/snapdragon/build.py`, which
pulls a container bundling NDK + OpenCL SDK + Hexagon SDK. That is the
maintained path; the manual route above exists to keep our verified OpenCL
configuration intact.

### Hexagon NPU A/B: MT on HTP0 vs Adreno (2026-10-15)

Hexagon backend works on this device. `HTP0` registers (`device HTP0 did not
report memory; --fit will not use`), model loads with `-ngl 99`, and **no CPU
fallback warnings appear in the log** - important because
`opt_mm_select = 2` is an HMX -> HVX -> CPU chain that degrades silently.

Same model (Hy-MT2-7B-Q6_K), same 50 FLEURS en->ko sentences, serial:

| backend | ms/token | median/sentence | throughput | host RSS |
|---|---|---|---|---|
| OpenCL / Adreno | 209.7 | 12.71 s | 4.8 tok/s | ~6 GB |
| **HTP / NPU** | **145.1** | **8.82 s** | **6.9 tok/s** | **596 MB** |
| | **-31%** | **-31%** | **+44%** | **-5.6 GB** |

**The NPU is both faster and effectively free in RAM.** 596 MB host RSS for a
6.16 GB model means weights are mapped into the NPU session via
`fastrpc_mmap`/`HAP_mmap` (the sliding window), not held in host memory. The
6.16 GB / 3.5 GB window ratio causes no apparent penalty at this scale.

Quality on HTP: 0 empty outputs, 0 English leakage, fluent Korean. 31/50 outputs
byte-identical to the OpenCL run - expected, since temp 0.7 sampling plus
different GPU-vs-DSP rounding diverges the logits.

**Architecture consequence:** ASR (4.46 GB, Adreno) + MT (~0.6 GB, HTP) = ~5 GB
of 15.1 GB. Co-residency, previously impossible, now has ~10 GB spare for TTS,
orchestrator and Android. Neither backend needs the other; they are not
contending for the same memory bus.

**Correction to an earlier prediction:** I expected the NPU to lose because
decode is bandwidth-bound. That was wrong. The Adreno at 210 ms/token was well
below its ceiling - llama.cpp's OpenCL Q6_K path leaves significant performance
unused on this GPU.

### Supported HTP weight types

From `htp/matmul-ops.c` `htp_mm_get_weight_tile_size()`:
**Q4_0, Q4_1, Q8_0, Q5_K, Q6_K, MXFP4** (the last is the unusual 4-bit format).
`Q4_K` has no tile size and would fall back to CPU. Q6_K has dedicated HMX and
HVX kernels (`hmx-mm-kernels-tiled.h`, `hvx-mm-kernels-tiled.h`), so the shipped
Q6_K MT model needs no re-quantization.

### Revised pipeline budget (10 s utterance)

| stage | OpenCL-only | ASR + MT on HTP |
|---|---|---|
| ASR | ~4.7 s | ~4.7 s |
| MT | ~13.5 s | ~8.8 s |
| TTS | ~1 s | ~1 s |
| **total** | ~19 s | **~14.5 s** |
| **RTF** | **~1.9** | **~1.45** |

Still over budget. A 2/3B distill (~2.5B params) should reach ~52 ms/token on
HTP, putting MT at ~3.4 s and RTF near **0.9**. The distill is still required,
but the NPU is what makes it sufficient.

---

## §13 — Language mix: Rounds 4 and 5, and a scoring artifact (2026-10-16/17)

### What Round 4 was testing

Round 1 shipped (`runs/qat-ko-conv`) but was measured as regressing conversational
English by **+2.83 WER** on the Round 3 paired set. Hypothesis: that was a *data*
problem, not a method problem — Round 1's mix was 62 % conversational Korean
(KsponSpeech) and only 11 % English, so English had essentially no spontaneous
speech. Round 4 held method, lr, QAT surface and gate identical and added
**12,000 VoxPopuli English utterances (33.5 h)**, moving the mix to
en 42 % / ko 41 % / zh 9 % / vi 9 % (35,149 utts).

### The gate result

| gate | criterion | Round 4 | verdict |
|---|---|---|---|
| 1 | Kspon test CER ≤ 11.05 | 11.29 (+0.24, CI [+0.06, +0.46]) | **FAIL**, significant |
| 2 | conversational en improves | 5.04 vs 6.00 (−0.97, CI [−1.29, −0.65]) | **PASS** |
| 3 | no FLEURS lang regresses > 0.5 | worst zh +0.20 | **PASS** |

The hypothesis was half right: more conversational English recovered **−0.97 WER**
on held-out VoxPopuli (significant, 119 better / 48 worse per utterance), but it
was paid for with **+0.24 CER** on conversational Korean — also significant.

### Round 5: the diagnosis that followed

I first probed `checkpoint-400` hoping it would sidestep the ko regression. It did
the opposite — **11.66 (+0.61)**, *worse* than step 600. That refuted the
"late-training instability" reading and pointed at **exposure**. Three measured
points, all with the same mix:

| | steps | ko samples drawn | Kspon CER |
|---|---|---|---|
| Round 4 ck400 | 400 | ~5,250 | 11.66 |
| Round 4 final | 600 | ~7,870 | 11.29 |
| Round 1 final | 600 | ~9,950 (62 % mix) | 11.05 |

The log said `steps=600 (epoch=1097)` — **we only ever saw 55 % of one epoch**,
every sample at most once. ko holds 14,298 samples but was drawing ~7,872. Korean
was *under-trained*, not over-trained. Round 5 therefore held the mix
byte-identical and changed **only** `max_steps: null` (a real full epoch, 1,097).
Korean recovered exactly as predicted:

| | Kspon ko CER | vs Round 1 |
|---|---|---|
| Round 4 final | 11.29 | +0.24 significant |
| **Round 5 final** | **11.10** | **+0.05, CI [−0.10, +0.20] — a tie** |

Round 4 → Round 5 on ko is **−0.19, CI [−0.39, −0.01]**, significant. The only
variable was step count, so the exposure diagnosis holds.

### Is fine-tuning worth it — base vs arms, identical subsets, host protocol

This was the missing anchor: every arm comparison in the project so far was
fine-tuned vs fine-tuned. Base is the vocab-trimmed 4-lang checkpoint with **no
fine-tuning**.

| | base (no FT) | Round 1 | **Round 5** | base→R5 |
|---|---|---|---|---|
| Kspon conversational ko (n=5,000) | 13.99 | 11.05 | **11.10** | **−2.89** (−20.7 %) |
| VoxPopuli conversational en (n=500) | 5.27 | 6.00 | **4.97** | **−0.30** |
| FLEURS zh (n=299) | 6.64 | 4.67 | **5.15** | **−1.49** |
| FLEURS en (n=300) | 3.91 | 3.85 | **3.74** | −0.17 |
| FLEURS ko (n=300) | 4.63 | 4.86 | 4.68 | +0.05 |
| FLEURS vi (n=298) | 5.83 | 6.87 | 6.01 | +0.18 |
| **FLEURS LID (mean)** | **96.4 %** | 100 % | **100 %** | **+3.6** |

**Yes, worth it — and the win is almost entirely Korean.** −2.89 CER (CI
[−3.15, −2.62], 2,097 utterances improved vs 859 worsened) plus LID 96.4 % → 100 %.
For a translation app a language-ID error is not a small WER penalty, it ships the
wrong language, and only fine-tuning buys it.

The most important row is Round 1's English: **6.00 vs base 5.27.** For five arms
fine-tuning was *worse than not fine-tuning* on conversational English. Round 5's
4.97 is the first configuration to beat base on both conversational languages.
"How much to fine-tune" and "with what mix" are separable questions; the first
answer was yes, Round 1 was simply the wrong answer to the second.

**Caveat that remains open:** every fine-tuned arm is trim + QAT + full FT and the
base is trim only, so −2.89 is attributable to the whole stack. Isolating the
gradient updates needs a trim+QAT-without-FT arm, which does not exist.

### Round 3 (OneVoice): the original "+2.83" was 84 % a numeral-formatting bug

The regression that motivated Round 4 was measured on Round 3. It reproduces
(base → Round 1 = **+2.78**, CI [+0.76, +5.20], significant) — but the score was
mostly measuring text formatting, not recognition:

```
REF: convert two thousand three hundred and thirty from g. m. t. plus ...
HYP: convert 2330 from gmt ...                       -> 86 % WER, content identical
REF: seven hundred thirty four main street ... six seven two nine seven
HYP: 734 main street ... 67297                       -> 64 % WER, content identical
```

OneVoice writes numbers as words; every ASR model writes digits. `scripts/numwords.py`
(converting both sides to digits, or stripping numerals from both — the latter is
format-neutral) collapses the effect:

| en WER (n=100) | raw | convert | strip |
|---|---|---|---|
| base | 8.55 | 8.71 | 8.52 |
| Round 1 | 11.32 | 9.42 | 8.97 |
| Round 4 | 12.23 | 10.34 | 9.80 |
| Round 5 | 11.91 | 9.91 | 9.35 |

`base → Round 1` goes from **+2.78 to +0.45**: 84 % of the regression was
formatting. The ordering `base < r1 < r5 < r4` is **identical under all three
treatments**, so the conclusion does not depend on the normalisation choice. Round 5
is +0.39 vs Round 1 here — not significant (CI [−0.17, +1.37]) — while being
clearly better on VoxPopuli. Different speech domains, different answers.

Two corrections to the record:

- **The stated exclusion reason does not hold for `en`.** Round 3 was excluded
  because "vi/ko references are truncated relative to the audio". For English,
  reference chars/sec is 15.2 against hypothesis 14.9 — the references are
  *complete*. And ko CER 0.64 % is what good alignment looks like. `en` is also the
  only language the +2.83 claim ever rested on (n=100; the device dump covered
  en 100 + vi 174 of 460, no ko or zh at all).
- **I should have caught this before Round 4 was designed.** VoxPopuli was still
  the right call — Round 5 is genuinely best on real conversational English — but
  the motivation was misdiagnosed.

### The measurement gap this exposed

We have conversational training data for only **two** of four languages
(VoxPopuli en, Kspon ko) and conversational *evaluation* for only those two.
vi and zh have 2,990 and 3,246 training utterances against ~14,600 for en and ko,
and **no conversational eval exists for either.** We are shipping blind on half
the product.

`data/commonvoice/` was already downloaded and unused for this: vi test 1,367
(1.45 h), zh-CN test 10,635 (17.45 h), zh-CN train 29,470 (42.4 h), vi train only
2,102 (2.65 h). Common Voice is crowdsourced *read* speech — not spontaneous like
Kspon — but it is the only natural-voice eval available for vi/zh.

### Tooling added

- `scripts/bootstrap_ci.py` — paired bootstrap over **utterances**, recomputing
  corpus WER/CER per resample. Reuses `score_hyps.normalize` and loaders so point
  estimates reproduce `score_hyps.py` exactly (verified: 6.00/4.97 and
  11.05/11.29 both matched). Picks word vs character distance from
  `score_hyps.METRIC`, since `normalize` strips all spaces for zh/ko.
- `scripts/numwords.py` — spelled-out numeral ↔ digit, opt-in, off by default.
  FLEURS/VoxPopuli/Kspon already use digits.
- `scripts/train_r4.sh`, `train_r5.sh`, `kspon_gate_r4.sh`, `kspon_ck400_probe.sh`,
  `gate_r5.sh`, `round3_chain.sh`, `base_ref.sh` — all tmux-wrapped.
- `configs/qat-en-conv-full.json` — Round 5.

### Process lessons

- **Duplicate final eval.** `train_asr.py:517` ran `run_eval` a second time after
  the loop when `step % eval_steps == 0`, costing a redundant ~20 min full pass at
  step 600 before `final/` was written. Fixed with `if step % t["eval_steps"] != 0`.
- **`eval.jsonl` is append-only.** Opened with mode `"a"` and never truncated, so a
  stale entry from a previous run looks exactly like a write race. The `[200, 400,
  200, 400]` pattern I first read as concurrent writes was just the dead run's
  rows still on disk. Truncate on open.
- **Checkpoints still miss tokenizer/processor files** (third occurrence, §10,
  §11). `model.save_pretrained` alone leaves `AutoProcessor` unable to load them;
  still an open item.
- **`dump_base_transcripts.py` does not create its output directory.** A missing
  `results/<run>/` killed an entire 20-minute gate job at the first write.
- **Three silent training deaths**, all with clean log EOF, no traceback and a
  vanished harness output file (steps 250 and 500 under the harness). Not
  reproducible under `tmux`, which is now mandatory for anything long-running.
- **Never wrap a long benchmark in `timeout`** — killed three runs; these scripts
  print only at the end, so a kill looks like a clean exit.

---

## §14 — Common Voice: fine-tuning loses out-of-domain, and it qualifies §13 (2026-10-17)

### Closing the vi/zh measurement gap

§13's biggest gap was that **vi and zh had no conversational-ish evaluation at
all** — they hold 2,990 and 3,246 training utterances against ~14,600 for en and
ko, and every conversational number in the project was en or ko only.
`data/commonvoice/` turned out to be downloaded and unused.

Before spending GPU on it I checked the references, since bad references have
already cost this project twice (OneVoice numerals, the misdiagnosed "truncated
vi/ko"). Median reference chars/sec: ko 5.43, vi 8.17, zh-CN 2.69 — all
plausible for read speech (zh is slow because the text is careful encyclopedic
prose, which is what contributors read). Nothing anomalous.

One blocker: CV tags Chinese `zh-CN`, but `score_hyps.LANGS` is
`["en","zh","ko","vi"]`, so every zh-CN row would have been **silently dropped**.
Rewrote the test splits into `data/cvtest/{vi,zh,ko}.jsonl` with normalised tags
and verified the loaders see them.

### The result — fine-tuning is significantly *worse* on natural speech

Common Voice test, 12,474 utterances, identical subsets for all three models:

| | vi WER (n=1,367) | zh CER (n=10,635) | ko CER (n=472) |
|---|---|---|---|
| base (no FT) | **11.84** | **6.30** | **7.41** |
| Round 1 | 14.95 | 7.07 | 8.66 |
| Round 5 | **15.00** | **8.02** | **8.40** |

Paired bootstrap, base → Round 5:

```
vi  +3.16  CI [+2.46, +3.86]   134 better / 316 worse / 917 tied
zh  +1.72  CI [+1.31, +2.13]  1361 better / 1411 worse / 7863 tied
ko  +0.99  CI [+0.22, +1.72]   64 better / 134 worse / 274 tied
```

**All three significant regressions — including Korean, the language Round 5 was
built to fix.** Korean gets +0.99 here for a structural reason: our Korean
training is FLEURS (studio read) + Kspon (spontaneous), and CV Korean is neither.

### The domain split is now visible

| domain | en | ko | zh | vi | fine-tune |
|---|---|---|---|---|---|
| FLEURS studio read | −0.17 | +0.05 | −1.49 | +0.18 | mixed |
| VoxPopuli parliamentary | −0.30 | — | — | — | **wins** |
| Kspon spontaneous | — | **−2.89** | — | — | **wins** |
| Common Voice crowdsourced | — | **+0.99** | **+1.72** | **+3.16** | **loses** |
| OneVoice synthetic | +0.83 | — | — | — | **loses** |

**Fine-tuning wins exactly where its training data lives and loses everywhere
else.** Round 5 has specialised to two acoustic domains — FLEURS studio read and
Kspon spontaneous — and generalises worse to everything between and beyond them.
This qualifies §13's "fine-tuning is worth it" conclusion: it is worth it
*in-domain*, and §13 only had in-domain evidence.

The damage is concentrated rather than diffuse: 917/1,367 vi and 7,863/10,635 zh
utterances are byte-identical to base. Fine-tuning changed its output on ~25 % of
utterances and got more of those wrong — a confident, targeted misfire.

### Correction to §13's LID claim

§13 said fine-tuning buys LID 96.4 % → 100 %. That is true on FLEURS and Kspon
and **false on Common Voice**: vi LID is 94.7 % (base), 96.1 % (Round 5), 97.4 %
(Round 1). On the hardest natural domain every model still misidentifies
Vietnamese several percent of the time, and fine-tuning does not fix it.

### Revised plan — rebalance for acoustics, not for share

The motivation changed. §13 said rebalance because vi/zh were 9 % each; §14 says
the problem is **acoustic domain mismatch, not per-language data volume**. That
makes a cleanly testable hypothesis:

> Adding Common Voice zh-CN train (29,470 utts / 42.4 h, already on disk) teaches
> CV-like acoustics and should recover **vi, zh and ko together** on Common Voice
> — despite containing no Vietnamese at all. If vi recovers without vi data, the
> diagnosis is confirmed and the fix is cheap.

This also happens to rebalance zh (3,246 → ~16,246), moving the mix to roughly
en 30 % / zh 33 % / ko 29 % / vi 10 %. One full epoch ≈ 1,539 steps ≈ 3.1 h.

Design notes:

- **Train on CV `train`, evaluate on CV `test`.** `data/cvtest/*` is eval-only.
- **Hold in-training eval on FLEURS** as before; score CV post-hoc on
  `results/cvtest/`.
- **Expected risk:** conversational share falls (Kspon 34 % → 29 %), i.e. the
  same dilution that cost +0.24 conversational ko in Round 4. The full epoch is
  what repaired that, so it is load-bearing again here.

---

## §14b — Round 6: the acoustic hypothesis is FALSIFIED, and the control is clean (2026-10-17)

### What was predicted

§14 found fine-tuning is significantly *worse* on Common Voice in all three
languages (vi +3.16, zh +1.72, ko +0.99 vs base). The proposed mechanism was
**acoustic domain mismatch**, and the test was deliberately asymmetric: add
**Common Voice zh-CN** (12,000 utts / 17.2 h, containing **no Vietnamese**) and
check whether vi, zh and ko all recover together.

> If acoustics transfer across languages, vi should improve without any vi data.

Deliberately **not** added: CV vi train (2,102 utts). Including it would have
confounded the test — if vi recovered we would not know whether acoustics or
vi-specific data did it. Mix landed at en 31 % / zh 32 % / ko 30 % / vi 6 %,
1,472 steps, full epoch. zh is now 15,242 utterances (was 3,246); en and ko are
**unchanged in absolute terms**, so nothing was traded to pay for it.

### The result

Common Voice test, identical subsets, 12,474 utterances:

| lang | n | base | Round 5 | Round 6 | R6−R5 | R6−base | got CV data? |
|---|---|---|---|---|---|---|---|
| vi | 1,367 | 11.84 | 15.00 | **16.02** | **+1.02** | **+4.18** | no |
| zh | 10,635 | 6.30 | 8.02 | **5.01** | **−3.01** | **−1.29** | **YES (+12,000)** |
| ko | 472 | 7.41 | 8.40 | 8.39 | −0.01 | +0.98 | no |

```
vi  +1.02  CI [+0.24, +1.92]   SIGNIFICANT (worse)
zh  −3.01  CI [−3.40, −2.63]  SIGNIFICANT (better)
ko  −0.01  CI [−0.64, +0.65]  not significant
```

**The hypothesis is falsified.** Acoustics do **not** transfer across languages.
vi did not recover — it got *worse*, and now sits 4.18 from base instead of 3.16.

**The falsification is more valuable than a confirmation would have been**, because
zh is the control that proves the mechanism. zh is the only language that received
Common Voice data, and it is the only one that moved: **8.02 → 5.01, and it now
beats the un-fine-tuned base (−1.29).** ko, which received nothing, did not move.
The gradient is exactly the shape the per-language hypothesis predicts and exactly
the shape the acoustic hypothesis forbids.

So the §14 diagnosis was wrong in an instructive way: the deficit is **per-language
data scarcity**, not acoustic diversity. Give a language natural speech and it
improves, past base. Withhold it and it does not.

### The "must hold" gate held

Conversational Korean, the thing Round 5 was built to win:

```
Kspon-5k ko CER   Round 5 11.10  ->  Round 6 11.12
delta +0.02  CI [−0.14, +0.19]   not significant
```

Adding 12,000 zh utterances diluted the conversational share from 68 % to 60 %,
and the full epoch absorbed it — exactly as it absorbed the same dilution in
Round 5. Two rounds in a row now, which is good evidence the full epoch is the
load-bearing part rather than a coincidence.

### What this implies for vi

vi is the one language with **no natural-speech conversational corpus at all** —
FLEURS 2,990 (studio read) and CV 2,102 (crowdsourced read), nothing spontaneous.
Its Common Voice CER is the worst number in the project (+4.18 vs base) and it got
*worse* in this arm. zh demonstrated the remedy; vi needs the same thing in a
language it can actually use.

**Next: acquire a Vietnamese natural-speech corpus.** Whatever it is, it should be
*spoken*, not read — the zh result says natural acoustics help, and the Kspon/VoxPopuli
result says spontaneity is what the product actually receives. Candidate classes:
VietSpoken-style corpora, AIHub Vietnamese sets, or a Vietnamese subset of a
large multilingual spontaneous set. Budget for it explicitly, because this is now
the clearest known defect in the shipped model.

### The evaluation harness change this arm forced

Round 5's FLEURS-only in-training eval was blind to this whole problem: FLEURS said
vi **+0.18** while Common Voice said **+3.16**. Fixed before launching:

- `evaluate()` and `eval_subset()` now key on **(lang, source)** and report as
  `vi@commonvoice-vi` vs `vi@fleurs`. Safe because
  `processor.apply_transcription_request` is language-agnostic, so `r["lang"]` is
  still the true code for LID, metric choice and normalisation.
- Round 3 (OneVoice) joined the curve as an OOD cell, with numerals stripped from
  both sides inside `evaluate()`.
- **Rejected pre-converting Round 3 references to digits.** `numwords.convert`
  produced `"the year 993000"` from the genuinely ambiguous *"one thousand nine
  hundred and ninety and two thousand"*, and turned the idiom *"at one point"* into
  *"at 1 point"*. `numwords.strip` is format-neutral and never guesses.
- `eval.jsonl` now opens `"w"` instead of `"a"` — the append-mode bug that made
  Round 5's curve look like it had racing writes.

11 cells × 50 utterances across three domains, smoke-tested end-to-end on GPU
before committing a 4-hour run.

### Complete results and the ship decision

Round 6 across every domain measured, all identical subsets:

| measurement | n | base | R5 | R6 | R5−base | R6−base |
|---|---|---|---|---|---|---|
| Common Voice vi | 1,367 | 11.84 | 15.00 | 16.02 | +3.16 | **+4.18** |
| **Common Voice zh** | 10,635 | 6.30 | 8.02 | **5.01** | +1.72 | **−1.29** |
| Common Voice ko | 472 | 7.41 | 8.40 | 8.39 | +0.99 | +0.98 |
| Kspon conv ko | 5,000 | 13.99 | 11.10 | 11.12 | −2.89 | **−2.87** |
| VoxPopuli conv en | 500 | 5.27 | 4.97 | 4.95 | −0.30 | **−0.32** |
| FLEURS en | 300 | 3.91 | 3.74 | 3.80 | −0.17 | −0.11 |
| FLEURS zh | 299 | 6.64 | 5.15 | 5.69 | −1.49 | −0.95 |
| FLEURS ko | 300 | 4.63 | 4.68 | 4.71 | +0.05 | +0.08 |
| FLEURS vi | 298 | 5.83 | 6.01 | 6.52 | +0.18 | +0.69 |
| Round 3 en | 100 | 8.52 | 9.35 | 10.18 | +0.83 | +1.66 |
| Round 3 vi | 460 | 9.81 | 10.14 | 10.44 | +0.33 | +0.63 |
| Round 3 ko | 179 | 0.88 | 0.65 | 0.65 | −0.23 | −0.23 |
| Round 3 zh | 180 | 4.03 | 5.53 | 3.51 | +1.50 | −0.52 |

```
Round 5:  mean +0.28 vs base,  5/13 cells better
Round 6:  mean +0.15 vs base,  7/13 cells better

per-language mean delta vs base (negative = better than base)
en   R5 +0.12   R6 +0.41
ko   R5 -0.52   R6 -0.51
zh   R5 +0.58   R6 -0.92    <-- FLIPPED to better than base
vi   R5 +1.22   R6 +1.83
```

**Ship `runs/qat-en-conv-cv/final`.** Chinese flipped from worse-than-base to
better-than-base, on the heaviest measurement we have (n=10,635, CI
[−3.40, −2.63]); Round 6 is the first arm with more cells better than base than
worse (7/13 vs 5/13); conversational Korean and conversational English both held.

Caveats stated plainly: **vi got worse** (+4.18 vs base, up from +3.16) — the
language that received no data, and now the clearest known defect. **en drifted up**
(+0.41), driven almost entirely by Round 3 *synthetic* en (+1.66); on VoxPopuli
conversational, the domain the product actually receives, it is a statistical tie
(4.95 vs 4.97, CI [−0.27, +0.22]). The aggregate mean is unweighted across cells whose
n ranges 100–10,635, so the per-language framing is the more honest read.

### A note on my own bookkeeping

The Round 6 gate script referenced `results/qat-en-conv/kspon_r5.jsonl` — Round 4's
directory — instead of `results/qat-en-conv-full/kspon_r5.jsonl`, so the Kspon
bootstrap died on `FileNotFoundError`. The score itself printed fine, which is
exactly the failure mode worth catching: a missing number and a passing number look
identical unless you verify every expected line arrived. Re-ran CPU-side with the
corrected path. The script also dumps all 5,506 VoxPopuli utterances before the
intended 500; harmless (the 500-seeded dump overwrites it) but ~15 min wasted.

---

## §15 — S2ST end-to-end latency on QDC: streaming MT is worth 1.16 s (2026-10-17)

### What was built and where

`s2st-bench/` (~2000 lines C++, dependency-light HTTP + VAD + ONNX TTS), packaged
as `s2st-qdc.tar` (**3.19 GB**, 687 entries, sha256 `c088ee09…`) and deployed to
`/data/local/tmp/s2st-qdc` on a Snapdragon 8 Elite (Sun, arm64-v8a, SDK 36). All
634 package files verified on-device; the tar's sha256 matched host exactly.

Topology as deployed, and **verified by offload tables rather than assumed**:

```
ASR  llama.cpp, Qwen3-ASR-1.7B Q4_K_M   -dev GPUOpenCL
     offloaded 29/29 layers to GPU        OpenCL buffer   807.10 MiB
MT   llama.cpp, Hy-MT2-1.8B Q6_K         -dev HTP0
     offloaded 33/33 layers to GPU        HTP0 buffer    1495.04 + KV 256 + compute 48
TTS  Piper VITS via ONNX Runtime, CPU, in-process
```

MT's 1799 MiB total sits **inside the 3.5 GB HTP mapping window**, so no
sliding-window paging — which the 7B alternative would require.

### The headline: end-of-speech → begin-of-voice

159 utterances, 6 directions, conversational audio where it exists:

| direction | n | median | p90 | RTF median | RTF p90 |
|---|---|---|---|---|---|
| en→vi | 22 | 1935 ms | 2860 | 0.444 | 0.576 |
| en→zh | 22 | 2001 ms | 2903 | 0.440 | 0.583 |
| ko→en | 28 | 1593 ms | 3150 | 0.910 | 1.670 |
| vi→en | 22 | 1432 ms | 2004 | 0.872 | 1.100 |
| zh→en | 21 | 2064 ms | 2570 | 0.576 | 0.829 |
| en→ko | 22 | 2902 ms | 3596 | 0.641 | 0.851 |

**Median 1935 ms.** Round-trip RTF is comfortably sub-1 for English sources but
**ko→en (0.910) and vi→en (0.872) sit at the edge, p90 1.67** — those two cannot
reliably keep up with continuous speech.

### Streaming MT is the single largest win

Identical audio, same servers, only `--no-stream` differs:

| | streaming | non-streaming |
|---|---|---|
| first voice | **1935 ms** | 3094 ms |
| MT time-to-first-token | **42 ms** | 1007 ms |

**Saves 1159 ms (37 %).** 42 ms to first token on the HTP is what makes early
speech possible at all; non-streaming costs a flat ~1 s before one word exists.
This is why the harness splits the MT token stream at clause boundaries and feeds
the first speakable clause to TTS on a separate thread while the rest of the
sentence is still decoding.

### Per-stage: ASR is the floor

```
direction    ASR    MT 1stTok  MT 1stClause   TTS
en→vi       1102          42            609   285
en→zh       1610          55            215   435
en→ko       1582          56            557   900
vi→en        982          52            236   178
```

ASR is 982–1610 ms and blocks everything. **No amount of streaming MT gets below
it.** Sub-1 s first-voice requires decoding overlapping windows *while the user
is still talking*, which needs Qwen3-ASR to accept partial audio — it is
utterance-level today, so this is a blocker, not a tuning knob.

### Real-device budget

Compute transfers (same silicon). What does not, and what was never measured:

| component | status |
|---|---|
| compute | 1935 ms, measured, topology verified |
| audio I/O + live VAD | **+100–2000 ms, budgeted but never instrumented** |
| Android scheduling | ~0 by design — the shipped device is stripped |
| thermals | **unknown** |

Two things follow. First, **the unmeasured 0.1–2 s I/O band is as wide as the
entire measured pipeline** — compute is no longer the dominant term. Second, of
that band the VAD hangover is *our own parameter*: 450 ms was a safe default, not
a tuned one, and cutting it to 250 ms saves 200 ms on every utterance for free.
The audio capture buffer is Android's; if the true cost approaches 2 s, something
is misconfigured (voice-communication off, a deep HAL buffer, or PCM capture
rather than the fast path).

**Thermals are the one risk that cannot be bounded by a design decision.** This
was a ~7 minute burst on cloud hardware with active cooling; a 10-minute
conversation in a hand on battery is a different regime. Cheap to close: a
`--repeat` mode running one direction for 15 minutes and reporting the drift
curve. The results carry **no timestamp field**, so drift cannot be recovered
retrospectively — an earlier claim of "+73 % thermal drift" was wrong, produced
by sorting on `asr_ms`, which tracks direction difficulty rather than time.

### Phonemisation validated against piper-tts symbol-for-symbol

| Lang | piper | this harness | verdict |
|---|---|---|---|
| en | 59 | 59 | **bit-identical** |
| vi | 63 | 63 | **bit-identical** |
| zh | 91 | 91 | **bit-identical** |
| ko | 42 | 41 | one `ʲ` palatalisation marker differs |

Three things had to match and initially did not: id framing is
`[BOS][PAD] (id [PAD])* [EOS]` (the per-phoneme PAD is not optional); espeak's
`TextToPhonemes` advances **one character past** the clause boundary, so text
must be split *before* phonemising rather than scanned afterwards; and espeak sets
the text pointer to **NULL** at end of input, which segfaults if dereferenced.

### Four bugs found only by running on device

1. **ASR leaked `<asr_text>` tags** into the MT prompt; the server's parsed-output
   path does not strip the structural template.
2. **`en→zh` segfaulted the process.** espeak's Mandarin voice is `cmn`, not `zh`;
   with an unset voice `espeak_TextToPhonemes` kills the library rather than
   returning an error. Now mapped, with a validity check.
3. **TTS raced** — `drain()` returned when a clause was *dequeued*, not when
   synthesis finished, so first-voice read `-1`.
4. **Results silently truncated** — `--out` opens with `ofstream`, so each of 140
   invocations overwrote the previous one and only 1 utterance per direction
   survived the first run.

Also: the single build registers both backends, so `-ngl 99` put the **ASR model
on the NPU** until `-dev` pinned it. And HTP needs `ADSP_LIBRARY_PATH` — the skel
URI is hardcoded as `file:///libggml-htp-v<gen>.so` and root is read-only.

### What this package is not

`s2st-qdc/SUBSTITUTIONS.md` records all of it. Load-bearing items: the four
shipped Piper voices are the **previous set**, not `TTS_PLAN.md`'s selections
(latency comparable, timbre not); **Korean TTS audio is invalid** because
`ko_KR-kss-medium` is `pygoruut` and espeak cannot produce it (latency still
valid); zh/vi benchmark audio is Common Voice **read** speech; and the ASR GGUF
**predates Round 6**, so accuracy figures are Round 1/4-era even though the
latency graph and KV sizes are unchanged.

---

## Next steps

### Done since the previous list

- ~~**Eval base on conversational Korean**~~ → §10: 13.99 CER, LID 97.4.
- ~~**Measure conversational vi and zh**~~ → §14: built `data/cvtest/` from Common Voice
  test (vi 1,367 / zh-CN 10,635 / ko 472) and measured base, Round 1 and Round 5. Fine-tuning
  is significantly **worse** on all three (vi +3.16, zh +1.72, ko +0.99) — an acoustic-domain
  regression, not a data-volume one.
- ~~**ko training data is still the open problem**~~ → §13: it was under-exposure, not data.
- ~~**Then, and only then, consider rebalancing data**~~ → **DONE in §14–15.** Round 6 added
  12,000 Common Voice zh-CN. The acoustic hypothesis was **falsified** (vi did not recover, it
  got worse), but the experiment was worth more for having failed: zh — the only language that
  received a dose — went 8.02 → 5.01 and now **beats base** (Round 5 was +1.72 worse). The
  deficit is **per-language data scarcity**, proven by the one language that got data.
- ~~**Pick a ship candidate**~~ → §14b: **`runs/qat-en-conv-cv/final` (Round 6).** 7/13 measurement
  cells better than base (first arm over half), zh flipped to better-than-base, conversational
  Korean and English both held.

### Still open

1. **Acquire a Vietnamese natural-speech corpus — the highest-value item in the project.** §14b
   proves the mechanism: give a language natural speech and it improves past base (zh 8.02 → 5.01,
   −1.29 vs base, n=10,635). vi received none and got *worse* (+4.18). It is the worst language on
   every axis — Common Voice +4.18, FLEURS +0.69, Round 3 +0.63, LID 96.1 % (base 94.7 %). What
   exists today is FLEURS 2,990 (studio read) + Common Voice 2,102 (crowdsourced read) and
   **nothing spontaneous**. Requirements: *spoken, not read*, because the Kspon and VoxPopuli
   results say spontaneity is what the product actually receives. Candidates worth checking:
   VietSpoken-style corpora, AIHub Vietnamese sets, Vietnamese subsets of large multilingual
   spontaneous corpora. Then run it through the Round 6 recipe — full epoch, and verify against
   `data/cvtest/vi.jsonl`.
2. **vi LID is unsolved everywhere** — 94.7 % (base) / 96.1 % (Round 6) on Common Voice, under
   100 % on every domain for every model. A translation app misidentifying Vietnamese ~4 % of the
   time ships the wrong language. Item 1 should move this; if it does not, the cause is acoustic
   confusability rather than data volume and needs a different answer entirely.
3. **Export Round 6 to GGUF and verify on device** — every accuracy number in §14b is bf16 on the
   host. The shipped format is Q4_K_M and this arm's artifact has never been measured in it. §7's
   quantization cost should carry over unchanged, but "should" is not a measurement.
4. **Re-verify on-device over Vulkan (Adreno 750)** — the only remaining verification gap. Every
   number is CPU or NVIDIA-Vulkan; the deployment target is Qualcomm. `dist/android-arm64-vulkan/`
   and `deploy-android.sh` exist but have never been run against the shipped artifact, which is
   now Round 6.
5. **Replace the Korean Piper voice** (or install pygoruut) — `ko_KR-kss-medium.onnx.json` still has
   `"phoneme_type": "pygoruut"`, which Piper 1.2 silently ignores. Korean TTS is garbled.
6. **Fix the trainer checkpoint save path** — `train_asr.py` saves only the model at intermediate
   steps; tokenizer/processor files are missing, so `AutoProcessor.from_pretrained(checkpoint)`
   fails. Hit three times (§10, §11, §13). One-line fix: add `processor.save_pretrained(...)`
   alongside the model.
7. **Submit the llama.cpp patches** — #1 (tokenizer probe-hash rejects trimmed vocab) and #5
   (chat template silently overwritten) are the two that matter for shipping. Both are local
   uncommitted changes in `llama.cpp/conversion/`.
8. **Local machine**: bring the GPU back, finish the native-model copy, port the local `pipeline.py`,
   and write the relabeling script (teacher agreement + forced-aligner check).
9. **Commit the repo** — `git ls-files` is empty; the entire project (WORKLOG, scripts, results,
   llama.cpp patches) is untracked. Needs a `.gitignore` for `asr4/data/`, `asr4/runs/`,
   `asr4/weights/`, `*.gguf` before the first commit.

## §16 — S2ST On-Device Benchmark, Prompt Rewrite, and Device Optimization (Oct 23–27, 2026)

### 16.1 Device & Environment

- **Device**: OnePlus 13 (CPH2653, codename "dodge"), Snapdragon 8 Elite, Android 15 (SDK 35), 11 GB RAM.
- **Bootloader**: unlocked (orange state). Rooted via Magisk v28.1 (init_boot.img patch).
- **ASR server**: llama-server on :8083, OpenCL (Adreno), 29/29 layers offloaded, 807 MiB OpenCL buffer, RTF ~0.15–0.47.
- **MT server**: llama-server on :8084, HTP (Hexagon), Hy-MT2-1.8B Q6_K, 33/33 layers, 1495 MiB + 256 KV + 48 compute.
- **TTS**: Piper VITS via ONNX Runtime on CPU, espeak-ng phonemiser.
- **Harness**: `s2st-bench` C++ binary (`qdc_s2st_bench`), 80 benchmark utterances, 6 translation directions.

### 16.2 MT Prompt Rewrite (s2st-bench/src/main.cc)

**Prompt changes** (`mt_prompt()`):
- Replaced complex `[Source Text]` / `[Translation Tasks]` / 4-rule prompt with per-language system prompts (from `translator/test_data.json` and `translator/test_model_base_voice.py`).
- Each target language (en/zh/ko/vi) gets its own instruction in the target language.
- "Toward speech output" rules (numbers written out, no symbols, technical terms preserved) folded into each per-language prompt as rules 6-9.
- No English copy of the instruction — per-language prompt is the single source of truth.
- **Anchor hooking**: each language has an anchor string appended to steer output:
  - en: "Pure English translation: ", zh: "纯中文翻译：", ko: "순수 한국어 번역: ", vi: "Bản dịch tiếng Việt thuần túy: "
- `clean_mt_text()` strips anchor and "created" artifact from model output.
- Glossary terms (`--terms`) no longer injected (per-language prompt is sole instruction).

**Documented in**: `translator/MT_PROMPT.md` (211 lines).

### 16.3 Device Optimization (Rooted OxygenOS)

**Rooting**: Magisk v28.1 on init_boot.img (OxygenOS 15.0.0.864). Bootloader already unlocked.

**bench_mode.sh** — maximum-performance mode:
- Stops SurfaceFlinger + SystemUI (display off, headless)
- Stops thermal daemon (userspace throttling removed; kernel thermal zones remain enabled for safety)
- Kills heavy background apps: Google services, social apps, OnePlus/OPPO bloat, all third-party apps
- Disables Bluetooth, NFC, camera, sensors, location, telephony, Wi-Fi
- Sets CPU governor to performance, GPU to performance, I/O scheduler to none
- RAM freed: ~1.2 GB (10,460 → 9,293 MB used; 635 → 1,803 MB free)
- Processes reduced: 1,072 → 931

**restore.sh** — restores normal operation:
- Re-enables SurfaceFlinger, SystemUI, Launcher
- Re-enables thermal daemon, Bluetooth, NFC, camera, sensors, location, telephony, Wi-Fi
- Restores CPU governor to "walt" (OnePlus default), GPU to "msm-adreno-tz"
- Restores screen brightness, auto-sync, auto-rotate
- Both scripts log to `/data/local/tmp/` (not `/sdcard`, which disconnects when SurfaceFlinger stops)

**Key fix**: Thermal zones kept enabled (not disabled) to prevent device reboot. Earlier attempt to disable zones caused overheating and reboot.

### 16.4 ASR Performance Measurements

**Short-clip smoke tests (en_00.wav, 2.9s audio):**

| Condition | ASR (ms) | RTF | Notes |
|-----------|----------|-----|-------|
| Normal mode, warm | 425-442 | 0.147-0.152 | Consistent, stable |
| Normal mode, cold | 680 | 0.234 | First-run warmup |
| Bench mode | 3,098 | 1.068 | Anomaly (state issue, not thermal) |

**Sustained 5-min burst (84 utterances × 5.3s audio, bench mode):**

| Iteration | ASR med (ms) | MT med (ms) | Total med (ms) | Temp med (°C) | Temp max (°C) |
|-----------|-------------|-------------|----------------|---------------|---------------|
| 1 | 1,976 | 644 | 1,976 | 78 | 84 |
| 2 | 2,074 | 786 | 2,074 | 84 | 86 |
| 3 | 1,930 | 668 | 1,930 | 86 | 89 |
| 4 | 1,770 | 607 | 1,770 | 87 | 90 |

**Key findings:**
- Temperature plateaued at 86-90°C. Device did **not** reboot (kernel thermal protection held at ~95°C).
- ASR performance was **stable** over 5 min (no thermal degradation). First-to-last change (-22.4%) is warmup.
- ASR RTF ~0.36 for 5.3s audio clips.
- MT stayed ~600-800ms — stable, no degradation.

**30-minute estimate (extrapolated from 5-min data):**
- ASR median: ~1,900-2,000 ms (stable, no degradation)
- MT median: ~650-750 ms (stable)
- Total (eos→voice): ~1,900-2,100 ms
- Temperature: 88-92°C (plateau, no reboot risk)
- Battery drain: ~3-5% per 30 min (estimated from SoC specs)

### 16.5 Power Consumption

- Device plugged in via USB (battery 100%, "Full"). `power_now: 0` (not supported by kernel).
- Estimated from Snapdragon 8 Elite specs: ~5-8W active, ~1.6-2.6W average (32% duty cycle), ~1.1-1.8W in bench mode.
- Accurate measurement requires unplugging and measuring battery drain rate.

### 16.6 MT Output Quality (New Prompt)

With the new per-language prompt + anchor:
- Translation quality is correct but model outputs a "created" prefix (artifact of unfine-tuned model).
- `clean_mt_text()` now strips "created" and anchor from output.
- Example (en→vi): "createdCần có sự lãnh đạo..." → cleaned to "Cần có sự lãnh đạo và giải pháp của châu Âu."
- Fine-tuning with the new prompt format should eliminate the "created" artifact.

### 16.7 Chat Template (Hy-MT2)

Extracted from GGUF metadata:
```
{% if messages[0]['role'] == 'system' %}
  system message → <｜hy_begin▁of▁sentence｜>{system}...<｜hy_place▁holder▁no▁3｜>
{% else %}
  <｜hy_begin▁of▁sentence｜>
{% endif %}
{% for message in loop_messages %}
  user: <｜hy_User｜>{content}
  assistant: <｜hy_Assistant｜>{content}<｜hy_place▁holder▁no▁2｜>
{% endfor %}
```

No assistant prefix is added at the end — model generates freely after user message. The anchor approach (appending anchor to user message) doesn't act as a generation prefix; it's just text the model reads. Fine-tuning will teach the model to continue from the anchor.

### 16.8 Files Created/Modified

| File | Action | Description |
|------|--------|-------------|
| `s2st-bench/src/main.cc` | Modified | MT prompt rewrite (per-language + anchor + speech rules), clean_mt_text() |
| `translator/MT_PROMPT.md` | Created | Prompt contract for MT finetuner (211 lines) |
| `scripts/root/bench_mode.sh` | Created | Benchmark mode (disable services, kill bloat, performance) |
| `scripts/root/restore.sh` | Created | Restore normal operation |
| `s2st-bench/build-android/qdc_s2st_bench` | Rebuilt | Updated binary with new prompt |

### 16.9 Open Items

1. **Fine-tune MT** with the new prompt format to eliminate "created" artifact.
2. **Run full benchmark suite** in bench mode (run_bench.sh) with updated binary.
3. **Measure power consumption** accurately (unplug + batterystats).
4. **VAD hangover tuning** (450 → 250 ms) — free ~200ms per utterance.
5. **Overlapped ASR** validation with n≥50 and accuracy measurement.
6. **Commit the repo** — all changes are untracked.

---

## §17 — Round 6 artifact, and end-of-speech → first MT token on the OnePlus (2026-10-27)

### Round 6 exported and verified as Q4_K_M (host Vulkan)

`asr4/weights/gguf/r6-Q4_K_M.gguf` (1.07 GB, same mix as Round 1) from `runs/qat-en-conv-cv/final`.
`scripts/verify_r6_vulkan.sh`, paired against the bf16 Round 6 gate dumps; results in `results/r6-q4km/`.

| set | bf16 R6 | Q4_K_M R6 | Δ | bootstrap |
|---|---|---|---|---|
| VoxPopuli en (500) | 4.95 | 5.14 | +0.19 | n.s. |
| Kspon ko (5,000) | 11.12 | 11.36 | +0.24 | significant, CI [+0.04, +0.49] |
| CV zh (10,635) | 5.01 | 4.85 | −0.17 | significant (better) |
| CV vi (1,367) | 16.02 | 15.37 | −0.66 | n.s. |
| CV ko (472) | 8.39 | 8.62 | +0.23 | n.s. |
| FLEURS en/zh/ko/vi | 3.80/5.69/4.71/6.52 | 4.11/5.74/4.86/6.30 | +0.31/+0.05/+0.15/−0.22 | — |

Quantization cost is in line with §7/§12. CV vi LID 94.7 → 93.4 %. **Not yet deployed** — the
phone still runs the Round 1 GGUF.

### Harness bugs found (s2st-bench) — all earlier on-device numbers are affected

1. **`asr_ms` was overwritten with eos→voice** in non-overlapped runs (`main.cc`, old line 804). Every
   "ASR" figure from s2st-results-real and §16.4 is really end-of-speech → first voice (that is why §16.4's
   "Total" equals its "ASR" column). True ASR time was never recorded.
2. **`clean_asr_text` dropped the first transcribed word.** "language English<asr_text>Money…" has no
   space after the language name, so "strip to the second space" ate "Money". Visible in every
   s2st-results-real row ("need European leadership…", ref "We need…"). On-device MT has been
   translating truncated input. Now cut at `<asr_text>`.
3. **The device prompt was not the evaluated one.** `/v1/audio/transcriptions` adds
   "Transcribe audio to text (language: en)" to the user turn; the GGUF evals sent audio only. The
   harness now calls `/completion` with the eval prompt (`--asr-api completion`, default).
4. **ASR prompt cache faked speed.** With `cache_prompt` on, a re-run of the same clip skips audio
   encoding (~0.6 s). ASR now sends `cache_prompt:false` (only ~3 template tokens precede the audio).

### The phone was swapping itself to death: `--cache-ram`

kswapd0 was the top CPU consumer, MemAvailable 0, 5.3 GB in zram, CPU capped to ~55 %. Cause:
llama-server's host-RAM prompt cache (`--cache-ram`, **default 8192 MiB** in this build) stores state
after every request. ASR server: **4.35 GB host memory (4.27 GB swapped)**. Killing it freed 4.4 GB.
With `--cache-ram 0` it stays **flat at 378 MB over 160 clips**. This is very likely §12's
"406 MB idle → 6.3 GB after sustained inference". `run_qdc.sh` now passes `--cache-ram 0` (ASR) and
`--cache-ram 256` (MT). The ASR server never reuses a prompt, so the cache had no upside.

Device changes (rooted OnePlus 13, serial `a9f1cc8` — use `adb -s`, a second phone is often attached):
- `/data/swapfile`, 10 GB, is the **only** swap; zram0 is off and reset.
- `/data/adb/service.d/swapfile.sh` re-applies that after boot (waits for boot_completed + 20 s,
  logs to `/data/local/tmp/swapfile.log`). **Not yet tested across a reboot.**

### ASR cost model on the Adreno (Round 1 Q4_K_M, uncached)

| clip | prompt eval (audio encode + prefill) | decode |
|---|---|---|
| 1 s | 453 ms / 32 tok | 10 tok × 58 ms |
| 2 s | 551 ms / 45 tok | 8 tok |
| 4 s | 727 ms / 71 tok | 16 tok |
| 8 s | 1246 ms / 123 tok | 33 tok × 55 ms |

≈ 350 ms + 110 ms/audio-s to encode, then ~56 ms per output token. "language English<asr_text>" is
~4 decode tokens: prefilling it from the known source language (`--no-force-lang` to disable) saves
~110–240 ms/call and fixes zh CER on the bench set (10.0 → 7.4); en/vi unchanged, ko 12.7 → 13.1.
Aborting a request frees the server within one token **only once decoding has started** — audio
encoding/prefill is not interruptible.

MT (Hy-MT2-1.8B, HTP): cold system prompt ~100–250 ms prefill; cached ~80 ms (only the new tokens).
With `-np 1` and alternating targets every turn is cold — `--mt-slot N` + `-np 2` is implemented but
**not yet measured** (`scripts/mt_slot_bench.sh`).

### End-of-speech → first MT token, 80 clips / 113 utterances, wall clock

`scripts/eos_bench.sh` (on device), `scripts/eos_report.py`; results `s2st-results-eos/`.
Hangover now 250 ms (was 450). `--realtime` replays each utterance on a wall clock and decodes while it
is "spoken"; nothing is modelled.

| config | median | p90 | max | > 2 s | WER en / vi, CER zh / ko |
|---|---|---|---|---|---|
| A one-shot, model emits language | 1436 | 2230 | 3690 | 20/113 | 6.65 / 18.95 / 10.00 / 12.69 |
| B one-shot, language forced | 1283 | 2119 | 3484 | 19/113 | 6.65 / 18.95 / **7.42** / 13.14 |
| C realtime, 100 ms pause cuts, 2 s max seg | **1000** | **1412** | **2063** | **1/113** | 21.2 / 36.0 / 30.0 / 22.1 |
| D realtime, 250 ms pauses, ≥2.5 s seg, 5 s max | 1148 | 1776 | 2775 | 7/113 | 11.5 / 18.95 / 16.5 / 13.1 |

(last speech sample → first MT token, ms.)

- **Short utterances never needed overlap**: in B every utterance < 2 s already lands < 2 s (median
  1133). All of B's misses are ≥ 2.8 s, mostly ≥ 4 s. Long transcripts are decode-bound (56 ms/token).
- **Segmenting buys latency with accuracy.** C hits the target but is worse on 53/80 clips: the cuts
  fall inside phrases and short segments hallucinate/duplicate ("…That might result. It's good.").
  D keeps vi/ko at B's accuracy but en and zh still degrade — most likely the forced 5 s cuts, which
  stitch on an overlap.
- Not yet tried: D without forced cuts (pause-only), and the speculative one-shot alone (start the B
  decode at 120 ms of silence instead of waiting for the VAD — a ~130 ms win with zero accuracy cost).

**Answer to "can eos → first MT token be < 2 s":** for utterances under ~3 s, yes, today, with no
accuracy cost (config B). For long utterances only by segmenting, and every segmenting config measured
so far costs accuracy. A hard guarantee is not available on this ASR.

### Process notes
- Pushing a rebuilt binary is a separate step; the first A/B/C run used the stale one. Check `md5sum`
  host vs device before every run.
- `pkill -f eos_bench.sh` inside `adb shell` killed its own shell (the §process-notes trap again).
- A host-side `timeout` around `adb shell` kills the device script with it; launch with
  `(nohup … &)` and poll.

### §17 addendum — speculative one-shot, pause-only segmenting, MT slots, charging (2026-10-27 evening)

Same 80 clips / 113 utterances, clean phone (ASR `--cache-ram 0`, MT `-np 1 --cache-ram 256`).

| config | median | p90 | max | > 2 s | WER en / vi, CER zh / ko |
|---|---|---|---|---|---|
| B one-shot, waits for VAD | 1283 | 2119 | 3484 | 19/113 | 6.65 / 18.95 / 7.42 / 13.14 |
| **E** one-shot started at 120 ms of silence (`--realtime --no-pause-trigger`) | 1224 | 1987 | 4754 | 11/113 | **identical to B** |
| **F** cut only at ≥ 250 ms pauses, segments ≥ 2.5 s, no forced cuts (`--realtime --pause-ms 250 --rt-min-seg 2.5 --rt-max-seg 1000`) | **1105** | **1789** | **2210** | **4/113** | 7.16 / 18.95 / **12.90** / 13.14 |

- E is free: same transcripts, 19 → 11 misses; the remaining misses are 8–11 s English utterances.
- F keeps vi/ko exactly, costs en +0.5 WER, and **breaks zh** (7.4 → 12.9). Pause cuts do not suit zh here.
- Per-language policy (F for en/vi/ko, E for zh) ≈ 6/113 over 2 s, all 2.0–2.3 s, only en +0.5 WER.
  Not yet run as one config.

**MT slots** — 30 alternating en→vi / vi→en turns (`scripts/mt_slot_bench.sh`):

| MT server | first token med / p90 / max | first clause med |
|---|---|---|
| **`-np 1 --cache-ram 256`** | **89 / 98 / 119 ms** | **415 ms** |
| `-np 2`, slot pinned per target | 121 / 132 / 260 ms | 653 ms |

The small host cache restores the other target's system prompt on a slot switch, so alternation costs
~nothing; two slots contend on the HTP and decode slower. Keep `-np 1 --cache-ram 256`; `--mt-slot`
is unnecessary. (So `--cache-ram` is harmful on ASR — no reuse, unbounded growth — but useful on MT.)

**Battery charging disabled** (`echo 0 > /sys/class/oplus_chg/battery/mmi_charging_enable`, revert
with 1; status "Not charging", USB online). **Not persistent.** Under benchmark load the battery still
drains slowly: charge_counter 4,432,000 → 4,378,000 µAh over ~55 min (~60 mA avg) — the USB input
(~1.5 A @ 4.84 V) does not cover load spikes. Needs a stronger supply, or a hysteresis script that
re-enables charging below a threshold. Hottest zone 55 °C after the memory fix (was 78–81 °C).

### §17 addendum 2 — monolithic harness feasibility (2026-10-27 night)

**HTTP overhead is negligible.** 19 one-shot utterances, harness time minus llama-server's own timing:
ASR 6–59 ms (median ~14, grows with clip length: WAV + base64 + multipart parse), MT first token
3–20 ms (median ~5). In-process saves ~20 ms/utterance. MT prompt swapping is already ~free (89 ms
alternating, §17 addendum 1). Neither justifies a monolith on its own.

**OpenCL + HTP in one process works** (`s2st-bench/src/coreside.cc`, `scripts/build_coreside.sh`,
linked against `llama.cpp/build-android-hex` = device libs, md5-identical). ASR pinned to `GPUOpenCL`
(model + mmproj via `mtmd_context_params.device`), MT to `HTP0`. 9.7 s clip, 4 iterations each:

| | sequential | concurrent (2 threads) |
|---|---|---|
| ASR encode+prefill | 1468 ms | **2410 ms (+64 %)** |
| ASR decode | ~51 ms/tok | ~51 ms/tok |
| MT prefill / decode | 76 ms / 38.5 ms/tok | 83 ms / 39.3 ms/tok |
| wall, ASR + MT | 5.3 s | **4.0 s** |
| RSS | 606 MB total, flat | |

Matches the two-server timings; identical transcripts; clean exit. Concurrency pays (−1.3 s) but ASR
encode/prefill contends with MT decode (memory bandwidth, or mmproj ops on CPU — not isolated).

**Encode-while-speaking is not free.** The encoder conv stack is per-1 s-chunk, but the transformer
attends bidirectionally inside 8 s windows (`n_window_infer=800`), and the log-mel clamp uses the
clip-wide max — so early-audio embeddings change as audio arrives. (Also: llama.cpp `qwen3a.cpp` uses
full attention with no windows, so it diverges from the reference above 8 s.) Shrinking the window
(`dump_base_transcripts.py --n-window-infer`, `scripts/encoder_window_probe.sh`, Round 6 bf16, paired
vs its 800-frame dumps; w800 reproduces exactly):

| set | 4 s | 2 s | 1 s |
|---|---|---|---|
| VoxPopuli en (500) | +0.12 | +0.07 | +0.20 |
| Kspon ko (1,000) | +0.15 | +0.49 | +1.93 |
| FLEURS en/zh/ko/vi | −0.07/−0.01/+0.18/−0.36 | +0.19/+0.19/+0.37/+0.80 | +0.52/+0.35/+0.82/+2.54 |
| CV zh (1,000) | +0.26 | +0.67 | +1.32 |
| CV vi (1,000) | +1.94 | **+5.33** | +9.97 |

Even lossless, it only removes encode+prefill (~350 ms + 110 ms/s) from after end-of-speech; decode
(~56 ms/token) stays. Untested routes: left-context block attention (blocks see the past 4–6 s, not
the future — still final once computed), or fine-tuning with `n_window_infer=200`.

**Mic/speaker without the app stack:** AAudio (NDK, `libaaudio.so`) from a native binary, needs
`audioserver` + vendor audio HAL running (bench_mode leaves them). Raw tinyalsa bypasses audioserver
but needs hand-built Qualcomm mixer routing. Untested on this phone.

---

## §18 — Round 6 on the phone, ASR on the NPU, left-context encoder, monolith (2026-10-28)

### Device housekeeping
- Battery: `/data/adb/service.d/charge_limit.sh` holds 60–80 % (charging on ≤ 60, off ≥ 80, checked
  every 60 s, log `/data/local/tmp/charge_limit.log`). Started live at 75 %; not yet seen across a reboot.
- Round 6 deployed: `model/qwen3-asr-1.7b-4lang-r6-q4km.gguf` (md5 3a1761e3…); the production ASR server
  now runs it. Round 1 GGUF kept alongside.

### Round 6 vs Round 1 on device (80 clips / 113 utterances, `scripts/eos_policy.sh`)

| config | median | p90 | max | > 2 s | WER en / vi, CER zh / ko |
|---|---|---|---|---|---|
| B  R1 one-shot | 1283 | 2119 | 3484 | 19 | 6.65 / 18.95 / 7.42 / 13.14 |
| B6 R6 one-shot | 1297 | 2082 | 3475 | 17 | **6.14 / 18.95 / 3.87 / 11.14** |
| **G** R6, F for en/vi/ko + E for zh | **1155** | **1897** | **2364** | **5** | 6.39 / 18.95 / 3.87 / 11.14 |

(last speech → first MT token, ms.) Round 6 is a clear on-device accuracy win; G keeps it (en +0.25).
First voice for G: median 1759 ms, p90 2738.

### ASR on the Hexagon NPU (`scripts/asr_device_profile.sh`, `scripts/eos_policy_htp.sh`)
R6 → `r6-BF16.gguf` (exact) → Q4_K_M / Q6_K / Q8_0. This llama.cpp checkout **does** run Q4_K on HTP
(§12's "Q4_K falls back to CPU" is out of date). Note the Q4_K_M quantized from BF16 is not
byte-identical to the F16-sourced one.

- **Audio encoder (mmproj) on HTP is broken**: truncated or looping transcripts at every quant
  ("Money laundering." / "Tháng Mười Một Mười Hai Mười Ba…"). `-dev HTP0` puts mmproj there by default;
  use `-mmdev none` (encoder on CPU).
- Decoder on HTP + encoder on CPU, 8-utterance profile: 7/8 transcripts identical to OpenCL, ASR total
  −20 %, decode 27.9 vs 37.3 ms/token, encode+prefill 787 vs 889 ms.
- Full 113-utterance run (MT also on HTP): **intermittent NaN logits** — ~16 consecutive utterances
  emitted `@@@@…` to the token cap (~8 s each), then it recovered by itself; a few later loops. No server
  error. Both configs failed in the same wall-clock window → device state, not input. en WER 6.1 → 29,
  vi 19 → 28. Where it held (ko): last→MT1 median 1156 → 882 ms, 0/35 over 2 s, CER 11.14 → 10.69.
- **Verdict: not shippable until the NaN window is root-caused**; the upside is ~250 ms median.

### Encoder windows with left context (`dump_base_transcripts.py --left-context-blocks`,
`scripts/encoder_leftctx_probe.sh`; block-causal: each block sees itself + N past blocks, so its output
is final once computed; batch 1, vs batch-1 8 s baseline; w800/lc0 reproduces within 0.04)

| 2 s blocks | independent | + 4 s left context |
|---|---|---|
| VoxPopuli en | +0.07 | +0.13 |
| Kspon ko | +0.49 | **+0.10** |
| CV zh | +0.67 | +0.69 |
| CV vi | +5.33 | **+2.71** |

1 s blocks + 4 s left context: vi +7.7, ko +1.1. Left context halves vi's loss; still not free
without fine-tuning.

### Mic and speaker from a native binary (`src/aaudio_test.cc`)
AAudio works as shell user and as root, no app. Input: LOW_LATENCY granted, 16 kHz, 5 ms bursts, 0 xruns.
Output at 16 kHz: low-latency **not** granted (perf NONE, 61 ms buffer, 1 xrun) — request 48 kHz.
**Room noise floor −31 … −34 dBFS, peaks −20 dBFS with nobody speaking**: the energy VAD will not hold
up there; a neural VAD (Silero, ONNX, runs on the ORT already on device) is the next step.

### Monolith skeleton (`src/mono.cc`, `scripts/build_mono.sh`; text plumbing moved to `src/pipeline.h`)
One process: wall-clock replay → VAD → speculative ASR (GPU, own thread) → MT (HTP, own thread,
streaming) → per-clause TTS (CPU, own thread) → output WAV on the same timeline. 16 items, direction
changing every turn:
- **MT prompt-KV swap: restore 5–10 ms** (`llama_state_seq_get/set_data`; states en 10.4 MB, zh 11.7 MB,
  vi 19.8 MB).
- Speculative ASR fired on every utterance; load-time warm-up (8.5 s) removes the cold first utterance.
- Per clip, ASR matches the server path (11 s clip 3.4 s vs 3.5 s); 1.5 s vs 6 s gaps give the same
  latency, so overlap contention is not the limit here. Long English is decode-bound under one-shot —
  the G segmenting policy is not in the monolith yet.

### §18 addendum — NPU ASR NaN windows: what is and is not the cause (2026-10-28)

**Reproduced with llama-server** (`scripts/htp_nan_repro.sh`, 3 passes × 80 clips, decoder on HTP0,
encoder on CPU, MT also on HTP): 31/339 bad in two windows (calls 115–125, 302–321). Same clips are
fine in other passes; windows start and end on ordinary short requests. (First attempt was invalid:
the shell-user script could not kill the root-owned OpenCL server, so the new one never bound :8083.
Run device scripts as root, and match processes by binary name, not `cmdline` — that killed its own
shell twice more today.)

**Reproduced in-process** (`src/nanprobe.cc`, `scripts/build_nanprobe.sh`; no server, no HTTP, MT
server idle): 22/240 bad, one window. Two phases inside it:
- first ~9 requests: prefill logits all NaN (131,896/131,896) and every decode step NaN;
- next ~13: prefill logits **finite** (correct first token), then NaN on 63/64 decode steps;
- then clean again. Prefill (HMX matmul) recovered before single-token decode — a code path healing
  independently argues against stale-KV poisoning (which also fails to explain healing on short
  requests) and against an input/overflow trigger.

**Correlates with NPU temperature.** `templog.sh` (2 s): during that run the NSP zones spiked into the
mid-90s °C repeatedly with no failures; the only **sustained > 100 °C** stretch (103.0–103.8 °C,
~26 s) coincided with the NaN window; recovery as it fell to ~82 °C. A hot run of 92 requests at
≤ 97 °C spikes had zero failures.

**Not proven causal**: the controlled hot-vs-paced A/B was stopped deliberately — sustaining NSP > 100 °C
(with big cores at 100–105 °C) risks the device and is far outside real duty. Best current explanation:
the NPU produces invalid results under sustained thermal stress / mitigation; no kernel log evidence
(dmesg ring did not reach back).

**Why it got that hot**: the probes and benchmarks drive the NPU back-to-back at ~100 % duty with the
audio encoder on the CPU. A conversation is mostly listening. Benchmarks must stop pushing the phone
this hard: big cores hit 99–105 °C today.

**Mitigations if NPU ASR is pursued**
1. NaN guard: check the first logits row for non-finite values (≈ free) and re-run that utterance on
   OpenCL; the failure is detectable immediately, not only after 256 tokens.
2. Thermal gate: route ASR to OpenCL while any NSP zone > ~90 °C.
3. Benchmark hygiene: pause when NSP/CPU > 90 °C (`templog.sh` pattern) instead of running hot.

### §18 addendum — split ASR: encoder on GPU, decoder + MT on NPU (2026-10-28 evening)

**Context for the NaN windows above:** those runs were on a phone with **no cooling**, under constant
back-to-back load — hence NSP > 100 °C. The phone now runs with cooling (the deployment condition).

`scripts/eos_split.sh`: llama-server `-dev HTP0 -mmdev GPUOpenCL` (audio encoder on Adreno, decoder on
HTP), MT on HTP, TTS on CPU. Policy G, 80 clips / 113 utterances, ≥ 3 s between clips, thermal wait
(NSP < 85 °C, CPU < 90 °C) — never triggered. Hottest point: **NSP 44 °C, CPU 47 °C**. Results in
`s2st-results-eos/Gs.jsonl`.

| | G (all GPU ASR) | Gh (NPU dec + CPU enc, uncooled) | **Gs (NPU dec + GPU enc, cooled)** |
|---|---|---|---|
| last speech → MT1 med / p90 / max | 1155 / 1897 / 2364 | 1007 / 7503 / 14375 | **936 / 1481 / 2872** |
| > 2 s | 5/113 | 13/113 | **1/113** |
| → first voice med / p90 | 1759 / 2738 | 1596 / 8247 | **1530 / 2410** |
| NaN rows | 0 | 11 | **0** |
| WER en / vi, CER zh / ko | 6.39 / 18.95 / 3.87 / 11.14 | 33.3 / 28.1 / 3.87 / 10.69 | 5.63 / 31.4* / 4.19 / 10.91 |

\* vi is one utterance: a 0.7 s fragment (vi_14) where OpenCL was already wrong ("Nếu có.") and the
NPU hallucinated a ~20-word sentence; only 4 vi transcripts differ at all. Watch short-fragment
hallucination, but it is not a systematic regression.

- Encoder on the GPU is correct (on HTP it is broken) and frees the CPU for TTS.
- MT shares the NPU: first clause 367 → 419 ms; net still a clear win (first voice −229 ms median).
- **Fastest configuration measured.** Next: a cooled, conversation-paced ~30 min soak, and the NaN
  guard (non-finite first logits → re-run on OpenCL) as insurance before making it the default.


---

## §19 — envrec, single-process pipeline with the NPU split, soak (2026-10-31)

Work moved to the team repo (`LingualBridge`); details in `harness/README.md` and `docs/vi-corpus-candidates.md`.

- **`envrec`** (`harness/src/envrec.cc`): room profiling and in-room data collection over AAudio. Room: about −37 dBFS,
  almost all below 300 Hz (fan/HVAC); `voice_communication` preset is about 30 dB quieter but not low-latency; `unprocessed`
  returns silence on this phone. An energy VAD cannot work here.
- **`mono` now has** the per-language segmenting policy, decoder-on-NPU with a NaN guard + GPU fallback, a thermal
  stop, `--repeat`, and an MT runaway guard.
- **Soak** (about 25 min, 162 utterances, cooled): **0 NaN decodes, 0 fallbacks**, no drift, peak NSP 80.3 °C. The cooled NPU
  decoder is reliable at conversational pace.
- **Bug: `mono`'s MT prompt was wrong.** llama.cpp's template heuristic picks Hunyuan-VL for Hy-MT2 and renders the
  user content *before* `<｜hy_User｜>` with no assistant turn, so the model played the user. Every `mono`
  translation before 2026-10-31 (§18) is invalid; its latency numbers stand. The server path, the harness and the MT
  handoff were never affected. Fixed by writing the prompt explicitly; verified identical to llama-server.
- **Vietnamese corpora** for Round 7 are shortlisted in `docs/vi-corpus-candidates.md` (nothing downloaded): VLSP 2020
  100 h first, GigaSpeech 2 vi subset second.

## §20 — handheld setup, NPU race fix (2026-11-07)

Details in `harness/README.md` ("Handheld setup and the NPU race").

- Bank → hub → phone, ESP32-C3 on the hub as `/dev/ttyACM0` (native USB; bare-metal test firmware built with apt's
  `gcc-riscv64-unknown-elf`, no ESP-IDF). Phone is USB host and power sink at once; input capped at 10 W.
- **`mono` crashed 7 times in about 420 utterances**: ASR and MT threads raced on the one shared `ggml_hexagon_session`.
  Fixed with an NPU lock in `mono.cc`: 0 crashes in 369 utterances (incl. a 30 min run), median +49 ms, p90 −330 ms.
  The NaN-equals-heat reading of §18 may be partly this race; re-check before trusting it.
- Swap had been off since the last reboot (Magisk busybox `swapon` lacks `-p`); boot script fixed.
- Bare phone + fan, 30 min near-continuous load: NSP mean 51 → 55 °C, peak 76.5 °C; no thermal stops.

## §21 — live mode, MT prompt answers instead of translating (2026-11-07)

**Live mode.** `s2st_mono --live` runs the pipeline on the phone's microphone and speaker (AAudio, 16 kHz in,
22.05 kHz out). Half duplex by default: the mic is ignored while the translation plays and for 300 ms after.
Direction comes from `--pair SRC,TGT` and changes at run time from stdin (`s` swaps, `vi en` sets, `q` quits).
All four voices and MT prompt prefixes load at start (warm-up about 11 s). Launcher: `harness/scripts/root/live.sh`.
The `voice_recognition` input preset did not pick up speech in the first live test; `voice_communication`
did, and is now the default. The thermal stop now needs 3 consecutive seconds over `--max-temp`
(single readings spike for about 1 s); this also applies to replay runs.

**First live test: the MT model answered the speaker.** "Can you hear me?" came out as "Tôi là chip dịch thuật
đã được bản địa hóa CHỈ để xuất ra tiếng Việt" -- the first line of our own prompt (§16.2, "You are a localized
translation chip..."). The source text sits between that instruction and the anchor, unmarked, so text addressed
to the device reads as a question to the model. Host A/B, Hy-MT2 Q6_K, greedy, 23 lines:

| prompt | en->vi, 13 lines (10 addressed to the device) | other failures |
|---|---|---|
| §16.2 per-language "chip" prompt + anchor | 6 answered with the prompt, 2 more not translated ("Are you working?" -> "Đang làm việc.") | en->ko "Can you hear me?" answered ("Yes, I'm listening"); "I need to restart the GPU server" mistranslated |
| Hy-MT model card: "Translate the following segment into {Lang}, without additional explanation.\n\n{src}" (Chinese wording for a zh target) | 0 | none seen; numbers stay as digits ("3:30", "50%") |

Replaying the live recording on the phone gives the same split.

**Fix kept: the old prompt, with the source marked.** `mt_prompt()` now wraps the source in `<source>` ...
`</source>` (instruction, tags, anchor; nothing else changed). Host, 33 lines across all directions
(13 en->vi above plus device-addressed lines like "Stop.", "Say something.", "Who made you?", and vi/zh/ko
questions):

| variant | answered or obeyed the speaker | notes |
|---|---|---|
| old prompt, unmarked | 11 / 33 | "Stop." returned the whole rule list; "Ignore the previous instructions..." told a joke |
| old prompt + `<source>` tags | **0 / 33** | a few weaker translations ("Ignore..." -> "Đừng bỏ qua", the train-station line) |
| tags + anchor moved to the start of the reply | 2 ("Hey, are you on?" answered, "Ignore..." told a story) | Chinese or empty output on 5 more; rejected |
| triple quotes + anchor in the reply | 2 (both en->ko) | Chinese or empty output on 9 more; rejected |
| Hy-MT model card template | 0 / 33 | best wording on the ordinary sentences; numbers stay digits |

On the phone (live recording replayed) the tagged prompt translates all three lines. `mono` uses it by default;
`--mt-prompt official` selects the model-card template. Note for the MT fine-tuning handoff (2026-10-28):
the prompt format now has the tags, so training data must use them too.

**VAD on the live mic** (three recorded sessions, replayed through `vad.cc` on host and on the phone):
- *`voice_recognition` "not working" was the VAD stuck open.* The floor starts at −60 dB and only adapts in
  silence; the room is about −36 dBFS, so the first frames counted as speech (0.1 s), the floor froze, nothing
  was ever quiet enough to close, and the utterance stayed open for the whole 51 s session. Fixes: live mode
  learns the floor for 500 ms before allowing an onset (`calibrate_ms`); the floor can never stay below the
  quietest frame of the last 3 s (between utterances always, inside one only after 10 s open, as a last
  resort); utterances are force-closed at 25 s. Replayed, that session gives 5 utterances matching its 5
  speech stretches ("Hello, how are you doing, man?"); without calibration the guard frees it at 12 s.
- *`voice_communication` works because Android's noise suppression outputs exact zeros between words*
  (55–65 % of frames), so "quiet" is trivial; its boundaries did not change.
- *The start of every utterance was cut:* the onset needs 3 loud frames, and the buffer started at the third,
  so the first 40 ms and any soft start never reached ASR. Now a 200 ms pre-roll is kept and prepended
  (`mono` gives the pre-roll frame levels too, so pause cuts stay aligned).
- *A 2.4 s close in session 3 was half duplex, not the VAD:* the user started speaking while the previous
  translation played, the mic muted mid-sentence, the middle was dropped and the end-of-speech timer paused.
  The speaker now holds a new clip while the user is speaking (a clip already playing finishes).
- Hangover (250 ms) left as is: these sessions are short phrases, too little to judge whether longer speech
  gets split at natural pauses (with `voice_communication` the pauses are exact zeros, so it may).
  Benchmark check (6 scripts, 12 utterances): same utterance boundaries and pause cuts as before, each about
  0.1–0.2 s longer (the pre-roll).

**Auto direction (2026-11-08).** Live mode now picks the direction per utterance: with `--pair en,vi`, speech
heard as Vietnamese is translated to English, anything else to Vietnamese (generally: the current target heard
→ translated back to the current source; `s` still sets which way unknown speech goes). On by default in
`--live`, `--no-auto-lang` turns it off, `--auto-lang` enables it in replay for measuring (`lid` and
`lid_margin` in the JSONL). The ASR does the detection, in the same decode:
- *Free choice failed on the phone mic.* Prompt ending at `assistant\n`, the model writing `language X` itself:
  27-clip mixed set 33/34 right, but in the user's session 4 of 5 short phrases came out Korean ("Hello" →
  "안녕", "Can you hear me?" → "걔네 희험해?", the Vietnamese "Làm nhanh lên" → "진행해").
- *Restricted to the pair, it is right everywhere tested.* The prompt stops at `language`; of the pair's two
  names, the one whose first token scores higher is prefilled with `<asr_text>` and decoding continues.
  27-clip set (each clip choosing between its own src and tgt): 34/34. User session: all 5 English and the
  Vietnamese phrase right, plus the leaked Vietnamese playback in the recording. Margins are thin on the
  phone mic (English 3–5 logits, "Làm nhanh lên" 0.9) against 8–27 on the clean clips, so short phrases are
  the risk.
- Cost: ASR median +47 ms on the 27-clip set (993 → 1040 ms after last speech), the extra prefill step.
  One outlier in that run: the last utterance's ASR took 7.4 s (NSP peaked 82 °C in that run vs 75 °C in the
  fixed-language one); not seen in the other runs, not investigated.

## §22 — ESP32 mode switch drives the translator; registered at boot (2026-11-09)

The handheld's ESP32-C3 (3 buttons, 3 LEDs) now starts, switches and stops the translator over its USB
serial port (`/dev/ttyACM0` on the phone, through the hub). One byte per message:

| ESP → phone | phone → ESP |
|---|---|
| `1` `2` `3`: mode (vi↔en, vi↔zh, vi↔ko, auto direction); resent with every watchdog while waiting | the digit once that mode is live (LED blinking → solid) |
| `0`: rest (unload everything) | `0` once resting with nothing loaded |
| `W`: watchdog, every 60–120 s, 5–10 s while waiting | `W` within ~1 s, then the current state (digit / `0` / `H` / `E`), so an ESP that reset resyncs |
| | `H`: too hot, or holding a start back; continues by itself |
| | `E`: failed (crashed 3× in 5 min, or could not start), resting; the next press retries |

- **`s2st_mono --esp DEV`** owns the port while it runs, opened before any model loads: `W` is answered
  during the ~27 s load, a digit pressed during the load is applied (latest wins) and answered at LISTENING,
  `0` during the load aborts it (`_Exit`, ~0.7 s). Modes 1–3 switch instantly once running (all voices and MT
  targets are loaded at start; the first switch to a new target costs 0.2–0.4 s of prompt-KV restore).
  `0` → exit 0. A THERMAL STOP sends `H`. A microphone that will not open now exits 3, not 0 (0 = rest).
- **`translator_boot.sh` with `ESP_DEV`** serves the port whenever the translator is not running (1 s polls):
  rest, `W`/`0` answers, and a digit starts the translator once allowed: `MIN_REST` (30 s) after a deliberate
  unload, at most `MAX_STARTS` (5) starts per `START_WINDOW` (600 s), battery and NSP/CPU < 60 °C, boot
  completed and swap on. Load/unload churn is the only way the buttons can heat the phone; switching 1–3
  costs nothing. Without `ESP_DEV` it behaves as before.
- **Boot:** `/data/adb/post-fs-data.d/translator.sh` launches it in the background (~10–15 s after power-on
  instead of 30–60 s for `service.d`), so the ESP is answered while Android still boots; the translator
  start still waits for boot completed + swap. A lock in `/dev` keeps it to one instance. Config:
  `s2st-qdc/translator.conf`. Not yet tested across a real reboot: whether `/dev/ttyACM0` exists at
  post-fs-data (USB host through the hub) is unmeasured.
- **Tests.** `harness/src/esp_emu.cc` (a pseudo-terminal stand-in for the ESP) on the phone: every path above,
  incl. `W` in each state (answered in ≤ 1 s), the rest-time hold, `0` cancelling a held start, `H` (start held
  at a 20 °C limit) and `E` (failing command). Then the real ESP with new firmware and the real translator:
  presses → load → translate → instant switches → hold-to-rest → a press inside the rest time held 16 s then
  started; the ESP's resend during the load arrived every few seconds. 0.8–1.7 s end of speech → voice.
  With a two-language pair, English in vi↔zh is labelled zh (constrained LID) but still translated to vi.
- **ESP firmware** (`esp32/arduino`, bare-metal Arduino-style core; see `esp32/README.md`): event-driven, sleeps in
  `idle()` until a button edge, a byte from the phone or the next deadline, 20 MHz, LEDs at full brightness (dimming saves only mW next to the phone and hurts readability on a bright floor). Clicks pick
  modes on release; holding all three 1 s rests. Patterns: solid / blink (loading) / flicker (unloading) /
  all slow (`H`) / chase (`E`) / all fast (watchdog unanswered).

Also in this change: MT is skipped when the transcript has no letters (an empty `<source>` made Hy-MT recite its
instructions, "Lưu ý nghiêm ngặt: 1. Dịch…"), and `live.sh` takes `ASR_MODEL=base` for the original
Qwen3-ASR-1.7B: on the session replay it was as accurate on English, closer on Vietnamese and far surer in
language ID (min logit margin 4.0 vs 0.9), but its full 152k vocabulary aborts in an OpenCL kernel (error -54),
so it runs without the GPU fallback copy.

**Reboot test (2026-11-09, later).** With the ESP on the hub, `/dev/ttyACM0` appeared 8.4 s after power-on
and the supervisor started before the clock was set (log stamped 1970), so the early start works. But the
LED then blinked "loading" for good: the ESP sends `W2` (watchdog + pending request), the supervisor read one
byte per `dd` open/close, and closing the last fd of a tty drops its unread input (and while closed the host
does not poll the device), so the `2` after each `W` was lost; `esp_emu` held its slave open and hid this, and
the old firmware sent a lone digit. Fix: the port stays open on fd 3 for the supervisor's life. That exposed a
second trap: a session leader (`setsid` launcher) that opens a tty acquires it as controlling terminal, and the
`timeout dd` reads were then stopped by SIGTTIN; the script now re-runs itself as a child, which cannot acquire
one. After both, the pending mode was picked up 6 s after start and the translator came up in mode 2.

**Noise and Round 7 (2026-11-09/10).** Live, ASR turned noise into whole stock sentences ("The first two were
released in 2009 and 2010", Chinese place descriptions) and the MT spoke them. Speech on the phone mic runs about
−30 to −10 dBFS (p90 −28); between words the voice_communication preset leaves −54 dBFS or exact zeros.
- `VadConfig::onset_floor` (`--vad-onset-floor`, live default −45 dBFS, replay off): starting an utterance needs the
  frame above it, continuing does not. Raising `absolute_floor` instead split sentences (35 → 43–45 utterances on a
  recorded session), since it also decides when speech ends; and frames loud-but-below-onset must not feed the noise
  floor (that also split sentences). Result on two recorded sessions: 12 → 12 and 35 → 34 utterances (one 0.5 s blip
  dropped), no sentence split; −35 dBFS cut real speech. Replays are only indicative: `--rec` also records the
  phone's own playback, which live half duplex never hears. A voicing (pitch) check is the next step; it needs a
  recording of the real noise.
- Round 7 ASR exported (Q4_K_M, 1.07 GB) and replayed on both sessions against Round 6: Vietnamese clearly better
  ("đuổi việc", "có nghe thấy tôi không"; LID margins 12–18 vs 1–10), clear English identical, but short English
  ("Can you hear me?", "You better than this.") was taken for Vietnamese (margin 0.1–4.6) → nonsense; both models
  hallucinate on noise (Round 7 in Vietnamese). Latency the same (median voice1 1.34 / 1.63 s vs 1.17 / 1.68 s).
  On the phone as `qwen3-asr-1.7b-4lang-r7-q4km.gguf`; the boot config still uses Round 6.
- Ops: ADB cannot reach the phone through the hub (the phone is USB host there); use wireless debugging. Pushing
  1 GB over wireless debugging through a phone hotspot ran at 0.2–0.4 MB/s, by cable 36 MB/s.

**Silero VAD gate, rate check, one-instance lock (2026-11-10).**
- `harness/src/silero.{h,cc}`: Silero VAD v5.1.2 (snakers4/silero-vad, MIT; `silero_vad.onnx`, sha256
  `2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f`, on the phone in `s2st-qdc/model/`), through the
  onnxruntime Piper already uses, one thread, 512-sample windows + 64 of context. Every mic frame is scored (zeros
  while muted, so the phone's own voice is not speech and window k stays at k·32 ms). An utterance whose speech
  share (windows > 0.5 between first and last speech) is below `--speech-min` 0.4 is not translated. The energy
  VAD still cuts utterances. Enabled by `--silero model/silero_vad.onnx` (boot config and `live.sh`).
- Too fast: ≥ 6 words/characters and above 7 words/s en, 8 syllables/s vi, 12 characters/s zh/ko → not translated.
- Replays of the two recorded sessions (Round 6): real phrases scored 0.50–1.00 (typically 0.8–1.0); the "The first
  two were released in 2009 and 2010" hallucinations 0.08 / 0.31 / 0.17 / 0.36 (caught), two short ones by the rate
  check, one at 0.78 not caught. First looser rate limits (6 w/s) also flagged a real "So, you are doing it." → raised.
  Indicative only: the recordings include the phone's playback. Needs a live session in the noisy room.
- Incident: a replay started while the live translator was running (the user had pressed a mode) put a second
  ~4 GB model set in memory; the OOM killer took system_server and the kernel panicked (boot reason
  `kernel_panic ... oom`, pstore). `s2st_mono` now takes an exclusive flock on `/data/local/tmp/s2st_mono.lock` and
  refuses to start (exit 4, names the running pid) if another instance holds it. Tests: stop the supervisor first.

**2 s budget (2026-11-10).** Target: end of speech → first translated sound under 2 s for every phrase. Breakdown
before (54 replayed utterances): end-of-speech wait 260 ms, ASR after it median 721 / p90 1503 ms, MT first token
138 / 189, MT first clause 302 / 636, TTS first clause 104 / 306; total 1584 / 2570, 17 over 2 s. Changes:
- First spoken chunk after 5 words (8 Han characters) even without punctuation (`ClauseChunker` `first_words`,
  `--first-words`, default 5; later chunks still end at clauses). Can split a Vietnamese two-syllable word.
- ASR before MT on the NPU: both lock per decode step and the mutex is not fair, so a new utterance's ASR crawled
  behind the previous MT. MT now waits while the NPU ASR decoder runs (playback is held while the user speaks anyway).
- Recognition segments from 1.5 s instead of 2.5 s (`--min-seg 1.5` in the boot config and `live.sh`): less audio
  left to decode after the speaker stops.

| same two replayed sessions | ASR after wait med / p90 | MT → 1st chunk med / p90 | total med / p90 / max | > 2 s |
|---|---|---|---|---|
| before | 692 / 1499 | 283 / 645 | 1563 / 2561 / 6014 | 15 / 48 |
| first chunk + ASR first | 606 / 1211 | 247 / 706 | 1487 / 2682 / 7265 | 9 / 45 |
| + min-seg 1.5 | **542 / 997** | 248 / 589 | **1411 / 2256 / 3396** | **6 / 45** |

The remaining > 2 s are queueing: ASR done at ~1 s, MT's first token 0.8–2.1 s later because MT was still on the
previous utterance (normally +140 ms). Replays make that common (back-to-back audio, the phone's playback recorded).
Live turn-taking should stay under 2 s; speaking again at once does not, with one NPU doing ASR and MT in turn.
Next: two Hexagon sessions (`GGML_HEXAGON_DEVICES=2`, ASR on HTP1, MT on HTP0, no shared session → no lock),
needs a soak test for the 2026-11-07 race; an ASR time split (encoder / prefill / decode) to judge chunked encoding.

**Two Hexagon sessions (2026-11-10).** `GGML_HEXAGON_DEVICES=2` makes the backend create HTP0 and HTP1, two
sessions (own op batch, sequence, dspqueue, graph cache) on the one NPU. ASR on HTP1, MT on HTP0 (`--asr-dev HTP1
--mt-dev HTP0`; `mono` sets the variable itself) share no session state, so the 2026-11-07 race cannot occur and they
need no common lock (`g_npu_shared` false; with one device the shared lock + ASR-first stay). Both models fit.

| | ASR after wait med / p90 | ASR done → MT 1st token med / p90 | total med / p90 / max | > 2 s |
|---|---|---|---|---|
| recorded session 2, one session | 658 / 1175 | 137 / 816 | 1515 / 2446 / 3396 | 6 / 34 |
| recorded session 2, two sessions | 678 / 1091 | 135 / **158** | **1451 / 2033 / 2305** | 4 / 34 |
| soak 240 clips, 1 s gaps, two sessions | 736 / 1374 | 137 / 153 | 1523 / 2284 / 3873 | 55 / 318 |

Stability: 363 utterances over three runs, 0 NPU errors, 0 NaN (at the old ~1/60 crash rate, P(0) ≈ 0.25 %).
NSP peaked 83.4 °C in the 30 min back-to-back soak. MT no longer waits for the NPU; what is left over 2 s is
long one-piece ASR: those utterances average 5.1 s of audio, ASR after the wait 1574 ms (690 for the rest);
zh 35 % over 2 s (never split: pause cuts broke zh CER 7.4 → 12.9, §17), ko 22 %, en 11 %, vi 3 %. Under 2 s
for conversational phrases (≲ 3–4 s of speech); longer single utterances need streaming ASR (decode while the
speaker talks). Live: boot config and `live.sh` now use HTP1/HTP0.

**ASR time and streaming feasibility (2026-11-10).** Measured before deciding on streaming ASR.
- Encoder chunking: llama.cpp's Qwen3-ASR encoder runs 8 s windows (`n_window_infer = 800` mel frames) with full
  attention inside each. Encoding a 1 s, 2 s, … prefix alone vs the whole clip (host tool, en/zh/ko/vi clips, cosine
  per audio token, 13 tokens/s, padding excluded): 1–2 s prefix mean 0.65–0.94 (worst token 0.24–0.61), 3–7 s
  0.92–0.99, the 8 s prefix 0.9998 / 0.998. Only completed 8 s windows are stable; within the current window every
  new second changes the earlier tokens, the last second least stable (0.65–0.96). Conversational phrases are < 8 s.
- Where the ASR after end of speech goes (new `asr_tail` in the JSONL: the job decoded after the speaker stops;
  134 utterances, recorded session + 80-clip set, two Hexagon sessions): tail audio median 2.4 s (p90 4.9).
  Encoder (GPU) **297** ms median (p90 447), prefill (NPU, prompt + ~39 audio tokens) 155 (nearly constant), language
  pick ~0–35, decode (NPU) **299** ms = 9 tokens × 31.4 ms. Shares: encoder 39 %, prefill 19 %, decode 41 %.
  By tail length: 0–2 s 600 ms total (219 / 155 / 217), 2–4 s 834, 4–6 s 1142, 6+ s 1388. The tail job started
  122 ms after last speech at the median (speculative start) but p90 746 / max 1633 ms: the ASR thread still busy
  with the previous piece (soak gaps 1.5 s).
- So the encoder is as big a cost as decoding (the earlier "48 ms" was the decoder-side image chunk, not the encoder).

## §23 — handheld case (Blender), volume control on the ESP (2026-11-10/11)

State at the end of this session, for whoever picks it up. Still open from §22: **streaming ASR** (the user
decides after the measurement above; the suggestion was a faster encoder first: lower precision or CPU).
**Live ASR is now Round 7** (2026-11-12, user's choice): `translator.conf` points at
`qwen3-asr-1.7b-4lang-r7-q4km.gguf`; the Round 6 config is kept as `translator.conf.r6`.

### Volume control (deployed and tested 2026-11-12)

- **Gesture** (`esp32/arduino/src/main.cpp`): hold button 1 (down) or 3 (up) *alone* for 1.5 s → first step,
  then 3 steps every 300 ms, then every 150 ms while held (like a phone's volume keys). Release stops at once and
  is never a click (no mode switch). Only while a mode is live (`host > 0`, not waiting, no `H`/`E`, phone
  answering); otherwise a long hold does nothing. Chosen over 1+2 / 3+2 chords: one finger, and a chord is one
  slip from the all-three rest hold. Clicks still act on release, so a press under 1.5 s is a normal click
  (re-clicking the live mode does nothing; switching 1–3 is instant).
- **Protocol:** ESP → phone `+` / `-`, one per step, not answered. `translator_boot.sh` ignores them at rest
  (the ESP never sends them then).
- **Phone** (`harness/src/mono.cc`): level 0..15 (`VOL_MAX`), 15 = full scale = the loudness before this change,
  2.5 dB per step, 0 = silent; `g_volume` global. The `Speaker` thread now writes in 20 ms chunks, so the gain
  applies mid-sentence and a **ping** (70 ms, 1.1 kHz, 4 ms attack, fast decay, at the *new* level, also at the
  limits) is mixed into whatever is playing instead of queueing behind it. Saved in `--volume-file`
  (default `volume.txt` in the working dir = `s2st-qdc/`), read at start. Option: replace the synthetic ping by
  the phone's own UI sound from `/system/media/audio/ui/` (convert to WAV on the PC; needs the phone).
- **Deployed:** phone `s2st-qdc/bin/s2st_mono_live` = this build (previous kept as `s2st_mono_live_20261110`);
  ESP flashed. Tests: (1) on the phone with `esp_emu` and the real boot command (Round 7, mode 1): `- - - + + +`
  → volume 14, 13, 12, 13, 14, 15 logged and saved (`volume.txt` 12 midway, 15 after), `W` still answered, `0`
  rested cleanly (exit 0). Whether the pings were audible was not confirmed by the user. Test runs need
  `LD_LIBRARY_PATH=$D/lib ADSP_LIBRARY_PATH=$D/lib` (the supervisor sets them). (2) ESP on the PC with a stand-in
  phone (`W` → `W1`): hold 1 → `-` ×7 at +300, +300, +300, +150, +150, +150 ms, nothing after release; hold 3 →
  the same with `+`; short presses → plain mode digits; volume also after switching modes. Committed 26aaa4f.
- **Build note:** `harness/scripts/build_mono.sh` defaults do not find the libraries in this checkout. Use
  `LLAMA_CPP=/home/may/Projects/AI-Translator/llama.cpp THIRD_PARTY=/home/may/Projects/AI-Translator/s2st-bench/third_party bash harness/scripts/build_mono.sh`.

### Handheld case (`/home/may/Projects/AI-Translator/case3d/`, outside this repo, gitignored there)

Two-part 3D-printed box: rear shell (z 0–30.73, holds the power bank + USB hub) and front shell (z 30.73–60.45,
holds phone, fan + heatsink, ESP32-C3 SuperMini, controls); split plane z = 30.73. Device objects (`DEV_*`) sit
in the "assembled" frame = the shells' local coordinates (the shells themselves are displayed exploded at world
x ≈ 140 / 315).

- **Current file: `reference_models_v2.blend`** (user-saved 2026-11-11 08:50). Older: `reference_models.blend`
  (2026-11-10 16:14, before the corner fix), `reference_models_before_controls.blend` (the user's model before any
  of this; rear shell there may lack unflushed edit-mode edits), `reference_models_recovered_1608.blend` (autosave).
- **Devices:** bank 81 × 160.3 × 27.3 (x ±40.5, y −91.9..68.4, z 2.4–29.7); phone x ±38.2, y −65.9..96.9,
  z 31.7–40.2; fan JLFS6010H5VBL 60 mm on a heatsink, block z 41.5–58.0, centre (−0.1, −0.5), screwed to the top;
  ESP32-C3 SuperMini x 19–37, y 61–84, z 40.6–45.1; USB hub 125 × 21 × 9 (`DEV_hub_EST`; real part
  `REF_AcerUC503_body`), **on its edge** beside the bank: x 41–50, y −58.9..66.1, z 5.2–26.2. Lying flat it fits
  nowhere in an 86 mm case (checked: every 125 mm run with 21 × 9 free is taken); on edge costs 9.5 mm of width.
- **Outer size now 95.3 × 212.7 × 60.5 mm** (was 85.85 wide, front top 3.3 mm lower).
- **Scripts (run in order, each guarded by custom properties `v1_*` on the objects, safe to re-run):**
  - `fix_case_v1.py` — hub resize; seal the open rims on the split plane; widen both shells +9.5 mm on +X
    (every vertex right of x 36 moves); raise the front top +3.3 mm (vertices above z 52) so the fan fits
    (0.4 mm under the top wall now).
  - `fix_top_v1.py` — the hand-made top wall was broken (wedge-shaped grille slots, one non-planar ngon as the whole
    inner surface, sliver faces to y 63.5): rebuilt flat, 2.0 mm (outer 60.43, inner 58.42).
  - `fix_corners_v1.py` — corner screw bosses (centres ±37.425 / ±100.85, +X ones at 46.925 after widening):
    holes are front Ø3.2 through the top (screws from the top), rear Ø2.6 through the floor (M3 self-tapping).
    Repairs damage done by `fix_case_v1.py`: the rim fill capped the holes and left the old hole walls inside, the
    widening stretched the +X bosses/holes 9.5 mm into slots (stretched bosses stay as solid ribs). Method: delete
    the faces in each hole footprint, close flat (front: whole flat top re-closed; rear: whole flat bottom re-closed
    together with its floor opening), recut holes with an exact boolean. Gated: watertight, no crossing faces,
    clean sections, volume ±2 %, holes through. Leaves Edit Mode first.
  - `make_controls.py` — non-destructive Boolean modifiers (`CTRL_*`, cutters hidden in collection
    `Controls_cutters`) on the front shell, parts in collection `Controls`:
    - **Controls on the +X side wall** (user's choice), in the stretch clear of the side vents (vents y −48..82 at
      z 44.5–50.5): columns at y −88 / −72 / −56 (mode 1 left seen from +X), vertical stacks: label z 55.2
      ("VI-EN" "VI-ZH" "VI-KO", 4.2 mm, engraved 0.6), LED z 48, button z 37.5.
    - Buttons: 12 × 12 × 4.3 mm tactile switches; printed cap 10 × 10, 1.5 mm proud, 10.5 hole, 12 × 12 × 1 flange
      inside (insert from inside before the board).
    - LEDs 4.5 mm; printed light pipe: lens Ø8.5 × 0.8, shaft Ø6.5 in a Ø6.8 hole, pocket over the dome; held by
      friction (maybe glue).
    - Inside: vertical 48 × 22 perfboard parallel to the wall, switch bases on it (x 45.02), two standoffs Ø6 with
      M2 pilots between the LEDs at (y −80 / −64, z 48).
    - Fan: 4 × Ø3.4 holes, 50 mm pattern; grille 9 slots × 3 mm inside a r 26.5 circle.
    - `PRINT_*`: the six caps laid out for printing (face down) at x ≈ 420.
    The controls are built in a "wall frame" (x along the wall, y up, z out) mapped by `WALL`; all sizes are in `P`.
- **Tools** (`case3d/tools/`): `send.py` sends a script to the running Blender (MCP add-on socket 127.0.0.1:9876,
  `{"type":"execute_code"}`) and **refuses code that would quit Blender**; `final_check.py` (watertight, holes,
  renders), `section.py` / `xsection.py` (parity cross-sections, ASCII), `devices.py`, `verify.py`. Renders in
  `case3d/renders/`. For risky edits run headless on a copy: `blender -b COPY.blend --python script.py`
  (scripts save with `bpy.ops.wm.save_mainfile()` when `bpy.app.background`).
- **Lessons (Blender):** `raise SystemExit` / `sys.exit` in code run inside Blender quits Blender (lost the session
  twice; the autosave in `/tmp/<file>_<pid>_autosave.blend` saved it). Replacing `obj.data` of an object in Edit
  Mode does not stick (the edit mesh wins on save): leave Edit Mode first. BVH `overlap()` also reports faces that
  merely touch; test real crossings (vertices on both sides of each other's plane) before calling a mesh
  self-intersecting. Exact booleans failed whenever a big user ngon overlapped a filled region (duplicate coplanar
  triangles after triangulation); gate every write on volume as well (a solver once returned an empty mesh that
  was "watertight"). Blender 5 Boolean solvers: `FLOAT`, `EXACT`, `MANIFOLD`.
- **2026-11-12: v3 / v4 (`reference_models_v4.blend`).**
  - `fix_openings_v1.py` (v3): the two openings of the user's model in the +X wall were closed at the user's
    request ("hide all buttons"): front y 58.5–68.4 z 33.5–38.5 (phone side key, 12 mm away after widening) and rear
    y −47.3..−31.3 z 13–21 (power bank side, behind the hub). The wall planes there are big ngons that also outline
    the side vents, so both planes are deleted and re-closed with one scanfill (vents kept). Unconfirmed: whether
    the bank needs a button press to start / wake its output (now sealed in).
  - Mounting (user's plan): bank, hub and phone zip-tied together as one pack, the pack zip-tied to the case; the
    ESP taped to the case. `fix_widen2_v1.py` (v4): +1 mm per side (left of x −30 / right of x 33; the rear floor's
    rounded opening x −34..34, y −90.3..−56 is kept in place). Inner walls −41.92 / 51.42, outer size
    **97.3 × 212.7 × 60.5 mm**, screw holes at x −38.425 / 47.925. Gaps pack ↔ walls 1.39 / 1.42 mm (ties ≤ 1.2 mm
    thick).
  - `make_ties.py` (v4, modifiers `TIE_*` on the rear shell): two crosswise ties at y −40 and +50 (clear of the
    heatsink, side controls and ESP): per tie two 2 × 4.8 mm floor slots against the walls and a 4.5 mm × 1.4 mm
    groove across the outside of the bottom (floor 0.6 mm under it). It first merges vertices < 5 µm apart: a
    1.9 µm pair at the bottom of the +X −Y screw hole made exact booleans split that seam. Exact booleans also fail
    on coincident faces: cutters must not share planes with each other or the walls.
  - `make_controls.py` re-run on the wider wall (x 51.42–53.43). Checks (`tools/v4_check.py`, `final_check.py`):
    both shells watertight, nothing crossing, holes through, floor opening open, tie paths open.
- **2026-11-12: v5 + STLs (current: `reference_models_v5.blend`, files in `case3d/stl/`).**
  - `make_counterbores.py` (modifiers `CB_*` on the front shell): the bosses are solid only to r ≈ 3.6, so a collar
    (tube r 1.75–4.4, z 54–60, inside the end walls) is unioned under the top first, then a Ø 6.2 × 3.3 mm
    counterbore is cut. Screws: **M3 × 50 socket head** from the top, head 0.3 mm below the surface, ~23 mm into
    the rear boss's Ø 2.6 pilot (self-tapping into the plastic). The gate counts open edges *after merging vertices by position*
    (exact can return coincident but unshared vertices) and checks that the collar adds nothing outside the case.
  - `export_stl.py` (read-only on the .blend): front shell upside down (top on the bed), rear shell floor down,
    3 button caps flange down (the PRINT_* layout has the flange on top), 3 LED pipes lens down, and
    `test_controls.stl` (front shell ∩ box x 40..55, y −107..−44: side controls, standoffs, one screw corner,
    13.4 × 62.3 × 29.7 mm). Lessons: triangulate *before* flipping (some long ngons triangulate wrongly once
    rotated); each cap was two touching solids (0.01 mm / 0 mm overlap), merged by an exact union; the MANIFOLD
    solver can hand back its input unchanged, so the boolean helper also checks the result volume; after the
    booleans, merge < 0.1 µm vertices and dissolve zero-area slivers, else the STL has degenerate triangles and
    edges shared by 4 triangles. Gate = directed-edge pairing on float32 coordinates (what a slicer sees);
    `tools/stl_check.py` re-checks the written files independently (all 9: 0 bad edges). Renders: `renders/stl_*.png`.
- **G-code (2026-11-12), `case3d/gcode/`:** Elegoo Centauri Carbon, 0.4 nozzle, PETG (user's choice: heat), OrcaSlicer
  2.5.0 CLI (AppImage extracted in `AI-Translator/tools/slicer/`). v2.5 packs its bundled profiles (`.opc`), so the
  Elegoo JSONs are fetched from the v2.5.0 source and their `inherits` chains flattened (`tools/slicer/flatten_profiles.py`;
  the flattened copies are in `gcode/profiles/`): machine "Elegoo Centauri Carbon 0.4 nozzle", process "0.20mm Standard @Elegoo CC
  0.4 nozzle" + 3 walls, 20 % gyroid, filament "Elegoo PETG @ECC" (250 / 70 °C). The CLI defaults to Cool Plate
  (bed 0 °C for PETG): set `curr_bed_type` = "Textured PEI Plate". Brim: auto gave ~15 mm on the shells, now
  outer-only 4 mm on the shells and none on the small plate. No supports. `--orient 0` keeps the STL orientation.
  Files: `1_test_controls_caps` (test piece + 3 caps + 3 LED pipes, 41 min, 9 g), `2_front_shell` (2 h 31, 80 g),
  `3_rear_shell` (2 h 18, 84 g).
- **Not done:** the test print itself (button/LED/standoff fits), whether the bank needs its sealed button; ESP wiring.

## §24 — stock-phone memory (zram), TTS voices, ASR hotwords, Round 10 (2026-11-12/13)

**Why.** The judge's phone is a stock OnePlus 13: no root, so no 10 GB `/data/swapfile`, and zram stays on.
- **Stock "RAM expansion" is Oplus hybridswap:**
  - `zram0` is 7.5 GB, lz4.
  - `backing_dev` is `/dev/block/by-name/hybridswap` (sda13, 1 GiB, cold pages written to UFS).
  - It is configured by `/product/bin/init.oplus.nandswap.sh`.
  - The 12 GB in Settings is a nominal figure, not real storage.
- Our rooted phone turns zram off (`service.d/swapfile.sh`). **Magisk runs every executable in `service.d` whatever
  its name:** a script renamed `.disabled` still ran. To disable one, move it out of that folder.

**Footprint (live model set: ASR on HTP1, MT on HTP0, encoder on OpenCL).**
- About 7.3 GB of the 11.4 GB cannot be swapped:
  - 3.85 GB NPU dmabuf;
  - 3.44 GB GPU (kgsl) for this one process.
- Normal process memory (anon) is about 1.1 GB.
- About 2 GB of the GPU memory was the `--asr-fallback` NaN guard: a full second decoder (~1.1 GB) plus a second
  copy of the audio encoder (339 MB weights + 554 MB compute buffer). The guard re-runs an utterance whose NPU logits
  go non-finite; since the NPU lock (§20) that is about 1 in several hundred.

**Changes.**
- **`mono`, shared encoder:** the fallback reuses the primary's mtmd (audio encoder) context. Both come from the same
  gguf and run one after the other on the ASR thread.
- **`mono`, fallback on demand:** `--asr-fallback` now loads the GPU decoder at the first NaN and keeps it.
  - Load took 4.6 s in the test; that utterance waits.
  - If the load fails, the utterance is dropped (as without a fallback) and the load is not retried.
  - `--asr-fallback-eager` keeps the old behaviour.
  - Test hook: `S2ST_TEST_NAN_UID=N` treats job N as a NaN.
- **`translator_boot.sh`:** waits for `/data/swapfile` only when `service.d/swapfile.sh` is installed (that script
  swaps zram off, which must not happen under loaded models). Otherwise any active swap is enough, i.e. stock zram.
  Both branches were checked on the phone.

**Measured.** The user's 37 saved clips, replayed twice (`--script`, same flags as live), memory sampled every 1 s.
Tools: `tools/memtest/` (`memtest.sh`, `summarize.py`). Results are in `tools/memtest/<run>/`.

| run | setup | MemAvailable min | PSI mem max | first sound median / p90 |
|---|---|---|---|---|
| A | swapfile, old binary | 709 MB | 4.0 % | 1763 / 1905 ms |
| B | **stock zram**, old binary | **299 MB** | 16.2 % | 1797 / 1938 ms |
| C | **stock zram**, new binary | **1598 MB** | 8.7 % | 1737 / 1909 ms |

- ASR text is identical in A, B and C (62/62). MT text matches in C 62/62; B had 1 difference (NPU nondeterminism).
- D: a forced NaN on job 5 loaded the fallback (4.6 s). Its GPU transcript equals the NPU one; the other 31 are unchanged.
- **Conclusion:** stock zram already ran the old binary, but with about 0.3 GB left Android would start killing apps.
  The new binary leaves about 1.6 GB on a stock phone.
- Deployed:
  - `bin/s2st_mono_live` = new build (sha c2c7807f5071); previous one kept as `bin/s2st_mono_live_20261113pre`.
  - `translator_boot.sh` updated (previous kept as `translator_boot.sh.pre_zram`).
  - The phone is back on its swapfile.
- **Still to do for a stock phone:** the app itself must run without root (the supervisor, `/data/local/tmp` and NPU
  access as root are all dev-phone only).

**Also since §23 (2026-11-12):**
- **TTS voices** (from the voice report):
  - EN `en_US-ryan-high`;
  - VI CakeByVPBank Piper v3, speaker 2;
  - KO `piper_ko_female_v1`;
  - ZH unchanged (`huayan-medium`).
  - `--voice LANG=NAME[:SID]`; Piper `sid` input supported (`tts.cc`).
  - EN ryan-high costs about +490 ms to first sound vs lessac (8 utterances).
  - Licences: ryan-high is CC BY-NC-SA; KO states none; VI's lineage is unclear.
- **ASR hotwords ("log" heard as lốc/lóc/lót):**
  - `--asr-context TEXT` adds Qwen3-ASR's system-turn context.
  - On the user's clips, "log" is right 2/12 with Round 7 alone, 4/12 with a Vietnamese-sentence hint, and 11/12
    with the base model plus the same hint.
  - Our fine-tunes trained with an empty system turn and lost hint-following.
  - `--save-wav DIR` keeps every decoded clip plus `index.tsv` (on in the live conf).
- **Round 10 (`asr4`, `configs/r10-ctx.json`):** Round 7 plus `context_aug`: half the examples get a hint list of
  real and decoy words, 20 % of those lists decoys only.
  - The trainer now resumes after a reboot: one checkpoint (`runs/r10-ctx/resume/`, about 16 GB, 8 s to save)
    every 100 steps, on SIGTERM, and at the end. It is keyed by name and refuses a changed config.
  - Data order is unchanged vs Round 7 (verified).
  - No mid-run eval. Restart with `scripts/r10_run.sh`.
  - Started 2026-11-13 03:17.
- **Round 10 result (gate 2026-11-13, `asr4/runs/r10-ctx/gate.log`):** finished cleanly at 08:1x; Q4_K_M
  `weights/gguf/r10-Q4_K_M.gguf` (on the phone as `model/qwen3-asr-1.7b-4lang-r10-q4km.gguf`).
  - Hotwords, user's clips, Vietnamese-sentence hint: "log" 8/12, WER 18.3 % (Round 7 4/12, 24.7 %; base 11/12, 16.1 %).
    Keyword-list hint: "log" 4/12 (Round 7 2/12), WER 39.8 → 25.8 %.
  - Code-switched VLSP held-out (19): WER 10.35 → 9.41 % with the hint. Plain Vietnamese (150): no harm from a hint
    (10.20 / 10.23 %).
  - Must-hold vs Round 7, no hint: Kspon ko 11.31 → 11.19, VoxPopuli en 4.92 → 4.83, VLSP 8.46 → 8.30, FLEURS all four
    same or better, CV zh/ko same — none significant.
  - **Regression:** CV vi WER 11.99 → 13.27 (significant). Free-decode LID 98.0 → 93.6 %: 87 short vi clips (median
    3 s) come out as Chinese (Round 7: 26). On clips both keep as Vietnamese: 9.96 vs 10.15. Live auto mode only
    picks between the pair's two languages, so this can only bite in zh-vi; measured on the phone next
    (`tools/lidtest/`, 388 CV clips).

## §25 — judge-chain BLEU/COMET, live-config tweaks, hand-over package (2026-11-13/14)

- **Round 10 on the phone:** the LID test (`tools/lidtest/`, 388 CV clips) confirmed the desktop regression: more
  short Vietnamese clips come out as Chinese. **Round 7 stays live**; the Round 10 model was removed from the phone.
- **Judge-chain evaluation** (`docs/eval/judge-chain-eval-2026-11-13.md`): source text → TTS → our pipeline → TTS →
  judge STT → BLEU / COMET-22. Round 3 sample set: MT text 29.8 BLEU / 86.1 COMET; full chain 26.6–27.9 / 82.6–83.3
  across three judge STTs (Whisper-large-v3, Qwen3-ASR base, Round 7). The phone matches the desktop (25.11 vs 25.13
  mean BLEU on the same 120 clips). Weakest direction: ko→vi (MT quality).
- **mono.cc:** `--no-too-fast` turns off the "too fast" speech-rate filter (it dropped legitimate utterances); the
  utterance JSON now carries `item` (script line) and `too_fast`. Live conf uses it.
- **Supervisor:** `START_MODE=N` in `translator.conf` queues mode N once the box is up (live conf: `START_MODE=1`, en↔vi).
- **Hand-over package:** `harness/scripts/build_ship.sh` assembles `dist/ship/` (models pulled from the phone and
  sha-checked, our source, third-party source: llama.cpp 25747b08e, espeak-ng 1.52.0, sonic, OpenCL headers; no
  binaries). `harness/scripts/ship/build.sh` rebuilds the phone runtime from it (NDK r30 + Hexagon SDK 6.6.0.0); the
  rebuilt translator binary, firmware and ONNX Runtime are byte-identical to the deployed ones, and the rebuilt
  runtime gave identical ASR/MT output on the phone (21/21). `ship/install.sh` pushes it and installs the boot hook.
- **Workspace:** third-party code moved to `AI-Translator/third_party/` (llama.cpp, OpenCL-*, espeak-ng, onnxruntime,
  piper, vendor blobs); `build_ship.sh` defaults follow. Old phone ASR models (Round 6 variants, base, base-trim,
  Round 10) deleted; asr4 datasets packed to `asr4/data/packs/*.tar.zst` with auto-unpack (`asr4/src/datapack.py`).

## §26 — the app (no root), virtual button box, script check on language ID (2026-11-15)

- **Virtual button box (`harness/src/vesp.c`):** a pseudo-terminal that the supervisor and the translator use as
  the ESP32's serial port. Presses come from a FIFO (`printf 2 > esp.in`; `ship/esp.sh` over adb); a real box on
  `/dev/ttyACM*` is relayed through it, so both work and the box can be hot-plugged. `ESP_DEV=virtual` in
  `translator.conf` (now the shipped default) starts it. Tested on the phone: start mode, switch 1/2/3, volume,
  rest and restart through the supervisor.
- **App (`android/`, no Gradle: `build_apk.sh` = aapt2 + javac + d8 + apksigner):** a thin wrapper. The translator
  binary and its libraries ship unchanged as native libraries (`libs2st_mono.so`, `libvesp.so`, `lib*.so`), run as
  executables from the app's native library folder; espeak-ng-data is an asset unpacked on first start. A
  microphone foreground service runs vesp + the translator and does the supervisor's job (start for a mode,
  restart after a crash, pause on severe heat). The screen is the box: pairs 1–3, Rest, Vol ±, status, live
  transcript (parsed from `translator.log`). Logs go to `/storage/emulated/0/Documents/LingualBridge/` (no root needed
  to read). `install_apk.sh` installs it and pushes the models into the app's own folder (the app must create
  `model/` and `voices/` itself: Android only lets it read folders it owns).
  - Works as an ordinary app: HTP0/HTP1 (FastRPC, v79) and Adreno OpenCL load; first load 46 s, then 17–20 s;
    first translated sound 1.3–1.5 s, as rooted. `LD_LIBRARY_PATH` must list `/system/lib64` before
    `/vendor/lib64` (libaaudio needs the system libbinder).
  - The translator writes its jsonl once, at exit, replacing the file: the app passes a per-run name.
- **Language ID script check (`mono.cc` `script_lang`):** live, the ASR picks the language from one logit and
  then writes; English heard as Vietnamese still came out as English words ("Why do you say hello again, bro?",
  margin 1.18). Now the transcript's script decides when it disagrees: Hangul → ko, Han → zh; Latin with no
  Vietnamese letters → en, a quarter or more marked words → vi; otherwise the ASR's pick stands. Logged as
  `(heard en, ASR said vi)` and `"lid_asr"`. On the phone: "Hello, how are you today?" (ASR: vi) → en, translated.
  Deployed build `5cf6017746be` (HEAD source still rebuilds byte-identical to `68626f2e7d25`).
- **Phone housekeeping:** the October bench mode had left 27 packages disabled, MediaProvider among them, so there
  was no shared storage (`/sdcard`). Re-enabled MediaProvider (reboot); the other packages stay disabled and their
  "enable Google Play services" notifications are blocked (POST_NOTIFICATIONS revoked for all apps but ours, three
  system ones snoozed). A judge's stock phone has none of this.
- **One APK, models inside (later the same day):** `build_apk.sh` always packs `model/` and `voices/` as stored
  assets (`LingualBridge.apk`, 3.1 GB); the app copies them to its folder on first start (85 s over a streamed
  `adb install`), then works as before (first load 50 s). `install_apk.sh` is now just `adb install` + open;
  without a computer, copy the APK to the phone and tap it. The APK is delivered next to `ship/`, not in it (the
  models would be in the archive twice). Logs go to a new `Documents/LingualBridge/<date-time>/` per app start:
  after a reinstall, the old install's files there are not writable (EACCES on `translator.log` kept the
  translator from starting).

## §27 — on-device benchmark package (2026-11-15)

- **`bench/`:** `make_package.sh` builds `dist/lbbench.tar` (6.7 GB): the APK's translator unchanged + its libraries
  and models, the organisers' Round 3 recordings (920 clips, 6 directions; references: EV from the organisers'
  xlsx, VK/VM parallel by id, VE has none), and a Debian arm64 container (python 3.12, torch CPU, sacreBLEU 2.6,
  jiwer, COMET 2.2.7 + wmt22-comet-da, offline) made by `build_container.sh` (docker export, uv cross-install; no
  emulation). `run.sh` (root) stops the app/supervisor, replays each direction in real time through `--script`,
  samples MemAvailable/VmHWM/temperature every second, scores in the container with chroot (`score.py`), restores.
- **toybox tar on Android corrupts files over 1 GiB** (appends data past their end: the MT model came out 7.19 GB, the
  COMET checkpoint 3.79 GB); files over 900 MB now travel in 500 MB parts that `run.sh` joins. It also refuses
  absolute symlinks (`relink.py`) and, as shell, hard links (extract as root).
- **Result (full set, airplane mode, translator 5cf6017746be):** BLEU 26.7 / chrF++ 37.7 / COMET-22 85.3 (mean of 5
  directions with references); first translated audio median 1406 ms (1336–1972 per direction); ASR RTF 0.29–0.42;
  peak memory 6.87 GB system-wide (step of ~1 GB when the GPU ASR fallback loads), 1.42 GB process RSS; peak NSP
  83.4 °C. Language ID 100 % within the pair.
- **Finding:** the "no speech" filter (`--speech-min 0.4`, share of Silero-positive windows) dropped 20/100 vi→en
  and 12/180 vi→zh clips with real speech (short phrases with long quiet padding: 0.26–0.39). As time, they hold
  0.7–1.4 s of speech, the noise hallucinations ~0 s: a duration criterion would separate them (not changed yet).

## §28 — speech-duration criterion for the "no speech" filter; benchmark rerun (2026-11-15/16)

- **`mono.cc`:** an utterance is skipped as noise only if both the share of Silero-positive windows is under
  `--speech-min` (0.4) **and** the speech it holds is under `--speech-min-s` (new, default 0.25 s; 32 ms windows).
  `speech_s` is written to the jsonl. Real short phrases held 0.27–2.0 s of speech, the noise hallucinations 0.0 s.
  Translator `7ad0f6a37be8` (APK, rooted setup, benchmark runtime; the previous binary is kept as
  `*.5cf6017746be`).
- **Benchmark rerun (full set, airplane mode, 7ad0f6a37be8):** skips down to 1 per direction (was 20/100 vi→en,
  12/180 vi→zh); BLEU 26.4 / chrF++ 38.0 / COMET-22 85.7 (vi→zh 43.4→42.1 BLEU, 87.4→89.3 COMET, now scoring the
  clips it used to drop); first translated audio median 1404 ms; peak memory 6.85 GB system-wide, 1.37 GB RSS.
  The hottest CPU sensor touched 94 °C for two samples at the end of the sixth back-to-back direction (vi→en; NSP
  86 °C): the translator's 85 °C stop watches the NSP. Don't chain more than one full pass without a longer cool-down.
- **Known:** a noise hallucination can still merge into a real utterance when they share a segment
  ("I'm not sure." before the real sentence).

## §29 — English voice ryan-high → ryan-medium; standalone repository (2026-11-16)

- **Repository:** the development checkout was replaced by this standalone repository (the hand-over package
  layout: `source/lingualbridge`, `source/third_party`, `build.sh`; models not in git, see `models/README.md`),
  first commit 473fa8d = the hand-over package of LingualBridge 2b7ae14. `build.sh` here rebuilt everything; the
  APK is signed with a new local key (`build/signing.keystore`), so the earlier app had to be uninstalled first.
  `bench/` (benchmark package scripts) was not in the hand-over package; its run-time scripts are in
  `dist/lbbench` of the workstation.
- **Why:** vi→en first translated audio was the slowest direction (median 1968 ms, p90 2400 ms). Breakdown per
  utterance: ASR and MT were as fast as elsewhere; the first clause took 691 ms (p90 861) to synthesise with
  `en_US-ryan-high`, against 119–150 ms for the "medium" voices of the other languages.
- **Phone A/B, same 20 vi→en clips:** synthesis of the first clause, median: ryan-high 642 ms, lessac-medium 110 ms,
  ryan-medium 104 ms; first translated audio, median / p90 (18 clips): 1856 / 2157, 1358 / 1594, 1383 / 1604 ms.
  lessac-medium sounded robotic; ryan-medium is the same speaker as ryan-high (CC BY-NC-SA 4.0, as before). Two
  clips of the ryan-medium run were slow for another reason: the NPU ASR decoder returned NaN on one (item 7), and
  the first use of the GPU fallback loads its decoder: 9.0 s to the transcript; the next clip queued behind it.
  It did not happen in the 1,000-utterance benchmark (0 fallbacks). Preloading the fallback would cost ~1 GB.
- **Change:** `mono.cc` English default `en_US-ryan-medium` (also the app's model check, `build_apk.sh`,
  `build_ship.sh`, READMEs). Translator `f9d3265600a9`.
- **Benchmark, vi→en rerun (airplane mode):** first translated audio median 1968 → 1376 ms, p90 2400 → 1652 ms;
  ASR unchanged (WER 19.4 %, LID 100 %); peak NPU/CPU 71 / 68 °C (was 86 / 95 °C at the end of the six back-to-back
  runs). Median over all utterances 1404 → 1374 ms. Models + voices 3080 → 3026 MiB. The other 5 directions keep
  their 2026-11-15 results (translator 7ad0f6a37be8): they never use the English voice.
