# AwayLiveTranslator

手機版會議即時翻譯：收音 → 語音辨識 (ASR) → 翻譯，全部在手機上執行，錄音與文字不會上傳。
桌面版是 AwayMeetingTranslator，這裡沿用它的辨識引擎、斷句方式與資料庫格式。

下載 APK：<https://www.awaysu.cc/software/awaylivetranslator>

- 語音辨識：Cohere Transcribe 2.0 Nano（`app/src/main/cpp/asr`，桌面版引擎的 ARM64 NEON 移植）
- 翻譯：Opus-MT 英→中／中→英（CTranslate2 + Ruy，INT8），中文輸出再轉成繁體
- 錄音：MP3（LAME，16 kHz 單聲道 48 kbps）
- 翻譯方向：英文語音 → 中文翻譯（預設），或 中文語音 → 英文翻譯；需要 Android 12 以上、arm64 手機

## 畫面

- 工具列（在最下面）：階梯式音量表（1/5）、開始／停止翻譯（3/5）、其他（1/5，上拉選單：翻譯方向、文字大小、斷句設定、術語表、資料庫、關於）
- 翻譯方向：英→中（預設）或 中→英；停止翻譯時才能切換，缺模型時會提示下載
- 斷句設定：停頓多久算一句結束（0.3–3 秒，預設 0.7）、連續講話最長多久就先切（5–30 秒，預設 20）；錄音中調整立即生效
- 術語表：一行一個 `正確寫法 = 翻譯 | 聽錯的寫法, ...`（格式同桌面版，存在 app 的 `files/glossary.txt`）。聽錯的寫法會在辨識文字中自動更正；有翻譯的術語先換成 ZZA、ZZB… 代碼讓 Opus-MT 原樣保留，翻完再換回指定翻譯；中→英時反過來用（`PO = 採購單` 會把「採購單」翻成 PO）；儲存後立即生效
- 上文字框：辨識結果（上方可選 ASR 種類、語言，右邊「複製」複製全部文字）
- 下文字框：翻譯結果（上方可選翻譯種類、語言，右邊「複製」）
- 資料庫：每次錄音一筆，可看辨識文字與翻譯、播放錄音，並擇一輸出 MP3／ASR 文字／翻譯文字，或刪除

## 模型

模型不包在 APK 裡。第一次按「開始翻譯」時會從
[awaysu/AwayMeetingTranslator-models](https://github.com/awaysu/AwayMeetingTranslator-models) 的 Release `v1`
下載到 App 私有空間（可中斷續傳，完成後比對 SHA-256）：

| 模型 | 大小 |
|---|---|
| Cohere Nano（`asm_meta.bin`、`model.safetensors`） | 約 870 MB |
| Opus-MT 英→中（`model.bin` 等 5 個檔） | 約 151 MB |
| Opus-MT 中→英（只在選中→英時下載，來源 Hugging Face [gaudi/opus-mt-zh-en-ctranslate2](https://huggingface.co/gaudi/opus-mt-zh-en-ctranslate2)） | 約 151 MB |

開發時可以不下載，直接把電腦上的模型推進去（debug 版）：

```sh
adb push <模型資料夾> /data/local/tmp/m
adb shell run-as cc.awaysu.livetranslator sh -c 'mkdir -p files/models && cp -r /data/local/tmp/m/* files/models/'
```

資料夾名稱要是 `files/models/cohere-nano`、`files/models/opus-mt-en-zh`、`files/models/opus-mt-zh-en`。

## 編譯與安裝

需要 JDK 17、Android SDK（platform 36、NDK 27.0.12077973、CMake 3.22.1）。

```sh
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

第一次編譯會從原始碼編 CTranslate2、SentencePiece、LAME（都在 `app/src/main/cpp/third_party`），約需數分鐘。
原生程式碼一律以最佳化編譯（debug 版也是），否則辨識與翻譯會慢到不能用。

## 不用螢幕與麥克風的自我測試（debug 版）

```sh
adb shell run-as cc.awaysu.livetranslator cp /data/local/tmp/test.wav files/selftest.wav   # 16 kHz 單聲道 PCM16
adb shell am instrument -w cc.awaysu.livetranslator/.SelfTest
adb shell am instrument -w -e dir zh-en -e wav zh.wav cc.awaysu.livetranslator/.SelfTest   # 中→英
```

會在 App 行程內跑：載入模型 → 辨識 → 翻譯 → 用音檔代替麥克風跑完整的即時流程並存進資料庫，
結果印在終端機與 logcat（tag `AwayTest`）。手機鎖定時也能跑。

Pixel 10 實測：5.3 秒的英文語音辨識約 0.7 秒，翻譯一句約 0.2 秒，模型載入 1–5 秒。

## 程式結構

| 路徑 | 內容 |
|---|---|
| `app/src/main/cpp/asr/` | Cohere 引擎：`cohere.c`（模型）、`core.c`（權重載入、矩陣乘法）、`par.c`（執行緒池）、`kernels_neon.c`（NEON 核心）、`zhconv.c`（簡→繁） |
| `app/src/main/cpp/mt/` | `mt.cpp`（Opus-MT）、`mp3.c`（LAME 包裝） |
| `app/src/main/cpp/jni.c` | Java ↔ 原生介面 |
| `Live.kt` | 即時流程（收音、斷句、辨識、翻譯、存檔）與畫面狀態 |
| `Vad.kt` | 依停頓把連續聲音切成一句一句 |
| `Engines.kt` | 辨識與翻譯引擎的執行緒包裝 |
| `Models.kt` | 模型清單與下載 |
| `Store.kt` | 資料庫（`files/sessions/<時間>/audio.mp3、asr.txt、translation.txt、meta.json`） |
| `RecordService.kt` | 前景服務：螢幕關閉或切到背景時繼續錄音翻譯 |
| `MainActivity.kt`、`DatabaseActivity.kt`、`Ui.kt`、`LevelMeterView.kt` | 畫面 |

## 與桌面版引擎的差異

- `kernels.asm`（x86-64 AVX2）改寫為 `kernels_neon.c`。
- 權重不再複製到記憶體，直接指向 mmap 的模型檔（省下約 0.9 GB 的 heap）。
- 執行緒不綁定核心：Android 會隨時把 App 移到不同的 cpuset，而且在 Pixel 10 上不綁定反而較快。

## 查過但沒有採用的做法

- **Google SpeechRecognizer**：單次辨識在停頓後就結束，長時間會議要不斷重啟、會漏字，所以不提供。
- **LiteRT-LM 的 Cohere Nano INT8**（`litert-community/cohere-transcribe-2.0-nano`）：官方 Android 函式庫
  `litertlm-android` 0.20.1 的 `Engine` 只接受 LLM 模型，載入時回報 `LlmMetadata not found`；要跑得自己從原始碼編 C++ 執行器。
- **TPU（Tensor G5）**：需要針對該晶片預先編譯的模型檔，目前沒有 Cohere 的。

## 授權

MIT © 2026 Chih-Wei Su (Awaysu)，見 [LICENSE](LICENSE)；第三方元件與模型的授權見 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
