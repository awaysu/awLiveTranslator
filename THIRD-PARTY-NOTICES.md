# Third-party notices

awayLiveTranslator builds on the following software and models.

## Compiled into the app (`app/src/main/cpp/third_party`)

| Component | Use | Licence |
|---|---|---|
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | runs the Opus-MT translation model | MIT |
| [Ruy](https://github.com/google/ruy), [cpuinfo](https://github.com/pytorch/cpuinfo) (inside CTranslate2) | matrix multiplication on ARM | Apache-2.0 / BSD-2-Clause |
| [spdlog](https://github.com/gabime/spdlog) (inside CTranslate2) | logging | MIT |
| [SentencePiece](https://github.com/google/sentencepiece) (with bundled protobuf-lite, Abseil, Darts-clone) | tokenizer of the translation model | Apache-2.0 (BSD-3-Clause / Apache-2.0 / BSD-2-Clause) |
| [LAME](https://lame.sourceforge.io/) 3.100 | MP3 encoding of the recordings | LGPL-2.0-or-later |
| AndroidX, Material Components for Android | user interface | Apache-2.0 |

LAME is linked into `libawaylt.so`. Its source is included unchanged under
`app/src/main/cpp/third_party/lame`, and the whole app can be rebuilt from this repository
with a modified LAME, as the LGPL asks.

Two small patches were made to CTranslate2 for Android (both marked
`awayLiveTranslator patch` in the source): `src/thread_pool.cc` (no thread affinity call,
missing in Bionic) and `src/utils.cc` (its element-wise thread pool is kept at one thread
on Android; the matrix products still run on several).

## Data shipped in the APK

| File | Source | Licence |
|---|---|---|
| `assets/zh_s2tw.txt` | Simplified → Traditional (Taiwan) table exported from [OpenCC](https://github.com/BYVoid/OpenCC) | Apache-2.0 |

## Models (downloaded on first use, not part of the APK)

| Model | Source | Licence |
|---|---|---|
| Cohere Transcribe 2.0 Nano | https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano | Apache-2.0 |
| Opus-MT English → Chinese | https://huggingface.co/Helsinki-NLP/opus-mt-en-zh | Apache-2.0 |
| Opus-MT Chinese → English | https://huggingface.co/Helsinki-NLP/opus-mt-zh-en (CTranslate2 conversion: gaudi/opus-mt-zh-en-ctranslate2) | Apache-2.0 |

## Speech recognition engine

`app/src/main/cpp/asr` is the engine of AwayMeetingTranslator (same author), ported from
x86-64 assembly to ARM64 NEON.
