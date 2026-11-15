# Judge-chain evaluation: BLEU and COMET (2026-11-13)

This report estimates the score the translator would get in the judge's pipeline:

```
source text --TTS--> speech --phone: ASR -> MT -> TTS--> translated speech --judge STT--> text --> BLEU / COMET
```

## Summary

- **Expected judge score (Round 3-style data): about 26–28 BLEU, 82–83 COMET-22.**
  - This holds whichever STT the judge uses among Whisper-large-v3, the original Qwen3-ASR-1.7B and our Round 7.
  - It does not include room acoustics or the judge's own TTS voice.
- **The translations themselves are good.** Our MT output scores **83–86 COMET** (89–91 on Round 3's zh↔vi sentences). BLEU looks low (25–30) because it only credits the exact wording of a single reference: correct paraphrases score as errors.
- **The phone reproduces the desktop exactly.** On the same 120 clips, the phone's mean BLEU is 25.11 and the desktop's is 25.13. So the desktop numbers below stand for the device.
- **Each stage costs a little.** Our ASR costs about **3 BLEU**. The judge's speak-and-transcribe step costs about **3 BLEU / 3–5 COMET** more.
- **The weakest direction is ko→vi** (about 15–17 BLEU, 73–77 COMET). That is MT quality, not ASR. It is the biggest lever left.
- **Whisper into Chinese is the one outlier.** It drops Chinese punctuation and mishears homophones: vi→zh scores 70.8 COMET with Whisper against 80.5 with Qwen.

## Setup

| Stage | What was used |
|---|---|
| Source speech | **FLEURS:** Piper with the phone's voices, reading the 267 test sentences that are parallel across en/vi/zh/ko. **Round 3:** the organisers' real recordings. |
| Our ASR | Qwen3-ASR Round 7, Q4_K_M, with the phone's prompt. The source language is given; on the phone subset it is the pair pick, as live. |
| Our MT | Hy-MT2 1.8B Q6_K: the same file as the phone (sha 31d752d8). The phone's exact "chip" prompt is compiled from `harness/src/pipeline.h`. Decoding is greedy, with mono.cc's length cap and blank-line stop. |
| Our TTS | Piper with the phone voices: en `ryan-high`, vi `csa-voice-piper-v3` speaker 2, zh `huayan-medium`, ko `piper_ko_female_v1`. |
| Judge STT | Each is told the target language: **Whisper-large-v3** (fp16, transformers); **Qwen3-ASR-1.7B base** (F16 GGUF, not trimmed); **Round 7** (F16 GGUF). |
| Metrics | **BLEU:** sacreBLEU 2.6, tokenizer 13a for en/vi, `zh` for zh and `char` for ko (no mecab available). **COMET:** Unbabel/wmt22-comet-da with source, hypothesis and reference; shown ×100. |
| Phone subset | `s2st_mono` script mode on the OnePlus 13 with the live flags (`--auto-lang`, `--segment-langs en,vi,ko`, Silero, `--no-too-fast`). The audio is the same Piper speech, 20 sentences × 6 directions. |

**Data.** FLEURS covers all six directions of the phone's three pairs, with 267 sentences each.

**Round 3** (organisers' sample set, `Round 3-Bộ dữ liệu mẫu`):

| Directions | Sentences | References |
|---|---|---|
| ko↔vi | 180 | paired texts |
| zh↔vi | 180 | paired texts |
| en→vi | 100 | "Tiếng Việt - Final" column of `OneVoice_E_to_V_samples_100.xlsx`: 79 AI-translated, 21 human |

vi→en could not be scored: its English column is empty in all 100 rows. None of Round 3 was used in ASR training.

## Results

### Full judge chain: BLEU / COMET×100

"Our MT text" is the translation as our pipeline wrote it. The other columns are what each judge STT transcribed after our TTS spoke that translation.

**FLEURS (267 sentences per direction)**

| Direction | Our MT text | Whisper-lg-v3 | Qwen3-ASR base | Qwen3-ASR R7 |
|---|---|---|---|---|
| en→vi | 29.75 / 86.78 | 26.43 / 81.67 | 25.80 / 81.45 | 25.76 / 81.88 |
| vi→en | 22.47 / 82.33 | 22.65 / 82.50 | 22.08 / 81.77 | 22.82 / 82.63 |
| zh→vi | 19.76 / 84.01 | 17.85 / 79.06 | 16.94 / 78.73 | 16.74 / 78.99 |
| vi→zh | 27.89 / 83.74 | 21.16 / 70.77 | 26.90 / 80.52 | 26.53 / 80.49 |
| ko→vi | 16.03 / 77.27 | 14.70 / 73.07 | 14.17 / 73.24 | 14.26 / 73.09 |
| vi→ko | 25.18 / 83.11 | 22.51 / 76.69 | 22.25 / 76.78 | 22.43 / 76.36 |
| **mean** | **23.51 / 82.88** | **20.88 / 77.29** | **21.36 / 78.75** | **21.42 / 78.91** |

**Round 3 (organisers' recordings)**

| Direction | n | Our MT text | Whisper-lg-v3 | Qwen3-ASR base | Qwen3-ASR R7 |
|---|---|---|---|---|---|
| en→vi | 100 | 26.79 / 82.58 | 23.79 / 78.02 | 26.19 / 79.20 | 25.96 / 79.14 |
| ko→vi | 180 | 16.42 / 83.52 | 15.84 / 81.21 | 14.81 / 80.49 | 15.31 / 80.61 |
| vi→ko | 180 | 24.99 / 83.38 | 23.82 / 79.89 | 22.43 / 78.95 | 23.15 / 79.16 |
| zh→vi | 180 | 33.43 / 91.08 | 30.59 / 88.88 | 27.57 / 88.85 | 30.87 / 89.02 |
| vi→zh | 180 | 47.16 / 90.13 | 39.01 / 84.89 | 43.54 / 88.64 | 44.21 / 88.30 |
| **mean** | | **29.76 / 86.14** | **26.61 / 82.58** | **26.91 / 83.23** | **27.90 / 83.25** |

**Phone subset (20 sentences per direction, run on the OnePlus 13)**

| Direction | Our MT text | Whisper-lg-v3 | Qwen3-ASR base | Qwen3-ASR R7 |
|---|---|---|---|---|
| en→vi | 28.78 / 85.87 | 25.69 / 82.82 | 25.66 / 81.15 | 26.55 / 82.98 |
| vi→en | 20.00 / 83.92 | 20.52 / 84.75 | 20.54 / 84.28 | 20.68 / 84.79 |
| zh→vi | 23.53 / 84.94 | 22.66 / 80.66 | 22.40 / 81.07 | 22.62 / 81.67 |
| vi→zh | 33.76 / 86.09 | 27.08 / 74.52 | 32.84 / 83.80 | 32.22 / 84.02 |
| ko→vi | 17.35 / 75.38 | 15.41 / 72.27 | 13.95 / 72.79 | 15.60 / 72.54 |
| vi→ko | 27.23 / 85.63 | 24.61 / 79.88 | 24.76 / 79.38 | 24.31 / 78.87 |
| **mean** | **25.11 / 83.64** | **22.66 / 79.15** | **23.36 / 80.41** | **23.66 / 80.81** |

### Where the points go (BLEU)

This compares MT on the true source text (no ASR) with MT on our ASR transcript.

| Set | MT on true text | MT on our ASR | ASR cost |
|---|---|---|---|
| FLEURS, mean of 6 | 27.17 | 23.51 | 3.7 |
| Round 3, mean of 5 | 32.84 | 29.76 | 3.1 |

| FLEURS direction | MT on true text | MT on our ASR | Phone (same 20 ids) |
|---|---|---|---|
| en→vi | 31.50 | 29.75 | 28.78 (desktop 29.50) |
| vi→en | 27.85 | 22.47 | 20.00 (desktop 21.65) |
| zh→vi | 21.12 | 19.76 | 23.53 (desktop 23.31) |
| vi→zh | 32.87 | 27.89 | 33.76 (desktop 32.88) |
| ko→vi | 20.10 | 16.03 | 17.35 (desktop 17.61) |
| vi→ko | 29.60 | 25.18 | 27.23 (desktop 25.82) |

- **Vietnamese source speech costs the most (about 5 BLEU).** Our ASR's Vietnamese WER is about 7%, against 3–5% for the other languages.
- **On the phone:**
  - No clip was sent in the wrong direction and none was skipped.
  - Pause-based segmentation split the Korean clips the most (1.65 pieces per clip), at a cost of about 0.3 BLEU.

**ASR error on the source speech (Round 7, our side of the chain):**

| Set | en | vi | zh | ko |
|---|---|---|---|---|
| FLEURS, Piper audio (WER/CER) | 2.95% | 6.89% | 7.44% | 13.02% |
| Round 3, real recordings (WER/CER) | 11.86%¹ | 6.81% (ko-vi set), 15.75%² (zh-vi set) | 3.10% | 4.91% |

¹ The OneVoice English references write numbers as words; the ASR writes digits.
² In some zh-vi items the Vietnamese reference covers only part of the audio: for example "Sốt." ("fever") for a 7-second sentence. 5 of the 180 transcripts are more than twice as long as their reference.

## Findings

1. **BLEU understates quality; COMET agrees with listening.**
   - A perfect paraphrase scores 15–20 sentence BLEU. For example, "In some places, just boiling water for one minute is enough, while in other places you need to boil it for several minutes." gets 16.6 against "In some areas boiling water for a minute is enough, in others several minutes are needed."
   - COMET puts our MT at 83–86, which matches the user's live test: Round 3 vi→en played in a noisy room translated well.
2. **The choice of judge STT moves the mean by only about ±0.5 BLEU.** The exception is the target language Chinese:
   - **Whisper:** drops Chinese commas and full stops, writes ASCII `?`, and mishears homophones (她→他, i.e. "she" heard as "he"; 这位→哲威, a phrase turned into a made-up name).
   - **Size of the effect:** vi→zh loses 7–8 BLEU and 13 COMET with Whisper, against about 1 BLEU and 3 COMET with Qwen. With punctuation removed from both sides, Whisper's vi→zh loss halves (FLEURS 27.9 → 24.3 instead of → 21.2).
3. **English output survives the judge's step unchanged** (vi→en is within ±0.5 for every STT). The ryan-high voice is fully intelligible.
4. **MT quality into Vietnamese is the ceiling.** ko→vi is about 16–20 BLEU even from perfect source text, and zh→vi on FLEURS about 21. These directions gain the most from a better MT model.
5. **Prompt choice: the official Hy-MT prompt beats our "chip" prompt on BLEU** (MT on true text, FLEURS):

   | Prompt | en→vi | vi→en | zh→vi | vi→zh | ko→vi | vi→ko | mean |
   |---|---|---|---|---|---|---|---|
   | chip (live) | 31.50 | 27.85 | 21.12 | 32.87 | 20.10 | 29.60 | 27.17 |
   | official | 29.91 | 24.94 | 22.51 | 34.84 | 20.83 | 33.67 | 27.78 |

   - **Why chip loses into zh/ko:** the chip prompt asks for numbers and symbols written as words, which suits TTS but not digit-based references. The official prompt gains most into zh/ko (+2.0, +4.1).
   - **Why chip wins into vi/en:** it scores higher for en→vi and vi→en.
   - **Numbers after the judge's STT:** spelled-out numbers did not hurt in the judge chain, since en→vi and vi→en barely change after any STT.

## Recommendations (by expected gain)

1. **Improve ko→vi and zh→vi MT.**
   - **Cheapest test:** pivot through English (ko→en→vi).
   - **Larger fix:** the distillation plan in `docs/mt/MT_DISTILLATION.md`.
2. **Consider a per-target prompt:** official for →zh and →ko, chip for →vi and →en. That needs a re-check of the speech output for spoken numbers and symbols.
3. **Chinese TTS clarity.** A clearer or slightly slower zh voice would reduce homophone errors, which hurt under every STT and most under Whisper.
4. **Vietnamese ASR** costs about 5 BLEU on vi-source directions. That is the remaining ASR lever, but Round 10 showed the risk to language ID.

## Caveats

- **Not measured:**
  - the speaker-to-mic path: room echo, loudness and noise;
  - the judge's own TTS voice.

  Our Piper Korean source voice is less intelligible (13% CER) than real Korean speech (4.9%), so FLEURS ko→vi understates real Korean.
- **Korean BLEU is character-level here.** With mecab or spBLEU tokenization the absolute Korean numbers would differ.
- **Round 3 en→vi references are mostly AI-made** (79 of 100), and vi→en has no references.
- **The phone subset is small** (20 sentences per direction): use it as a consistency check, not a precise score.

## Reproducing

Everything is in `AI-Translator/tools/e2e_bleu/` (gitignored). Every stage saves each item as it finishes, so rerunning a script resumes where it stopped.

| Script | What it does |
|---|---|
| `run.sh` | FLEURS TTS → ASR (Round 7 Q4_K_M) → MT (`e2e.py`), then Round 3 (`r3.py`) |
| `phone/phone_chain.sh` | phone subset, one ~5 min batch per direction |
| `phone/score_phone.py` | scores the phone subset |
| `run_stt.sh` | TTS of our translations → Whisper-large-v3 (`stt.py`) |
| `run_judge.sh` | Qwen3-ASR base and Round 7 as judge STT, then COMET + BLEU (`judge_score.py`) |

COMET runs in `.venv-comet312` (Python 3.12, `unbabel-comet` 2.2.7), because COMET does not run on Python 3.14.

The full per-direction tables are in `out/score.txt`, `out/r3/score.txt`, `out/stt/score.txt` and `out/stt/judge_report.txt`.
