# オフライン翻訳・音声入出力・ASR 活用ガイド

`pyodide-llm` がブラウザ単体（完全オフライン）で提供する翻訳モデル、Web Speech API による音声入出力（STT / TTS）、Web Audio API による録音・音量/無音検出、および Pure-NumPy オフライン ASR（文字起こし＋字幕生成＋翻訳連携）の構成と使い分けをまとめる。

---

## 1. オフライン翻訳モデルと機能

実装根拠: `catalog/models.json`・`src/page/translating.ts`・`src/page/picker-state.ts`

### カタログ収録の翻訳モデル一覧

モデルピッカーでは `src/page/picker-state.ts` の `isTranslationModel()` / `getTranslationModelBadges()` により翻訳向けモデルが識別・バッジ表示される。

| 系統 | モデル ID（`catalog/models.json`） | 用途・特徴 |
|---|---|---|
| **Firefox Translations（軽量 NMT）** | `firefox-en-ja`（約 43.8 MB） | 英→日の高速オフライン翻訳（IntGemm 量子化＋shortlist） |
| **Firefox Translations（軽量 NMT）** | `firefox-ja-en`（約 59.5 MB）/ `firefox-ja-en-android`（約 44.0 MB） | 日→英の高速オフライン翻訳（デスクトップ版 / モバイル省容量版） |
| **PLaMo 3 Translate（PFML 翻訳 LLM）** | `hf-plamo-3-translate-0.8b` / `-0.8b-q2` / `-2b` / `-2b-q2` / `-8b` | 文体指定（`polite`/`plain`）・コンテキスト・用語集に対応する日本語高品質翻訳 |
| **CAT-Translate（翻訳 LLM）** | `hf-cat-translate-0.8b` / `1.4b` / `3.3b` / `7b` | 文脈を活かした日英翻訳（端末メモリに応じてサイズ選択） |

### 翻訳オプション・用語集・ワンクリック連携（`src/page/translating.ts`）

- **言語・文体指定**: `TARGETS`（既定は日英自動判定 `Japanese ⇄ English (automatic)`）と `FORMS`（`""`: 指定なし、`polite`: です・ます、`plain`: だ・である）を `translateAsked()` で検証。URL クエリ `?target=<code >&form=polite|plain` からも指定可能。
- **用語集（Glossary）とコンテキスト**: `glossaryOf()` が 1 行 1 ペアの用語集を解析する。区切り文字は `\t`・`=>`・`→`・`=` に対応し、`#` 開始行はコメントとして無視する。解釈できない行は `unreadSaid()` で行番号を通知し、100 語以上または合計 4,000 文字以上では `glossaryWarning()` がチャンク圧迫の注意喚起を出す。
- **ワンクリック翻訳・部分選択翻訳**:
  - `detectTranslationDirection()` が日本語文字とラテン文字の比率から `en-to-ja` / `ja-to-en` を自動判定。
  - `buildOneClickTranslationHandoff()` はチャット応答などを最大 12,000 文字で切り出し、既定の軽量モデル（`firefox-en-ja` / `firefox-ja-en`）へ受け渡す。
  - `extractSelectedTextForTranslation()` はチャット出力の選択範囲から制御文字・ゼロ幅文字を除去し、既定 4,000 文字上限で安全に翻訳入力へ渡す。

---

## 2. 音声入出力（Web Speech API STT / TTS）

実装根拠: `src/page/voice.ts`

ブラウザ標準の Web Speech API をゼロ依存で利用する軽量レイヤ。`detectVoiceSupport()` で `SpeechRecognition`（または `webkitSpeechRecognition`）と `speechSynthesis` の利用可否を判定し、非対応ブラウザでは該当コントロール（`#voice-mic` / `#voice-tts-row` / `#voice-tts-controls`）を自動非表示にする。

- **音声入力（`VoiceInputController`）**:
  - 既定ロケールは `navigator.language || "ja-JP"`。
  - マイク開始時は進行中の TTS 読み上げを自動で `tts.interrupt()` してハウリングを防ぐ。確定文字（`isFinal`）を `#prompt` へ反映し、実行ボタン（`#run`）が有効ならそのまま送信する。
- **読み上げ（`SpeechQueueController`）**:
  - 速度は `0.5x`〜`2.0x`（`MIN_TTS_RATE` / `MAX_TTS_RATE`、`clampTtsRate()` で 0.1 刻み正規化）、音声話者・有効状態とあわせて `localStorage`（`pyodide-llm:tts-settings`）に永続化。
- **長文読み上げの段落ハイライト**:
  - `splitTtsParagraphs()` が長文を空行・改行単位でインデックス付き段落に分割し、`enqueueParagraphs()` で順次読み上げる。
  - `createTtsParagraphHighlighter()` / `setActiveTtsParagraph()` を `setHighlightListener()` と接続することで、現在読み上げ中の段落要素に `tts-reading-active` クラスと `data-tts-active="true"`・`aria-current="true"` を付与（必要に応じ `scrollIntoView`）し、完了・中断時に自動解除する。

---

## 3. ネイティブ音声録音・音量メータ・無音/ミュート検出

実装根拠: `src/page/audio.ts`

オフライン ASR 向けの音声入力は Web Audio API + `MediaRecorder` で 16 kHz モノラル Float32 PCM（`TARGET_AUDIO_SAMPLE_RATE = 16_000`）へ正規化する。

| 項目 | 仕様・実装関数 |
|---|---|
| **録音時間上限** | `MAX_AUDIO_SECONDS = 30` 秒（超過時は `createRecordingSession()` が自動停止） |
| **MIME ネゴシエーション** | `negotiateRecorderFormat()` が `audio/webm;codecs=opus` → `audio/webm` → `audio/mp4`（Safari 向け）→ `audio/ogg;codecs=opus` の順で選択 |
| **添付ファイル検証** | `validateAudioFile()` が `.wav` / `.mp3` / `.webm` / `.ogg` / `.flac` / `.m4a` を検査し、`mixToMonoFloat32()`・`resamplePcmFloat32()` で 16 kHz モノラル化 |
| **収録前処理プリセット** | `AUDIO_CAPTURE_PRESETS`: `noisy_speech`（AEC/NS/AGC すべて有効・既定）と `studio_raw`（すべて無効）。`localStorage`（`pyodide-llm:audio-capture-constraints`）へ保存 |
| **SNR / 品質診断** | `evaluateAsrSignalQuality()` が RMS・ノイズフロア・推定 SNR（dB）・クリッピング率を算出し、SNR < 15 dB またはクリッピング率 > 1% なら `noisy_speech` を推奨 |
| **音量メータ・無音/ミュート検出** | `computeAudioLevel()`・`detectSilenceOrMute()`・`createAudioLevelMeter()` が RMS（既定しきい値 `0.005`）・ピーク（ミュートしきい値 `1e-4`）・連続 15 フレームから `active` / `silent` / `muted` を判定 |
| **安全終了とマイク解放** | `createRecordingSession()` が `user` / `timeout` / `background` / `pagehide` / `track_ended` のいずれでも `releaseMediaStream()` でトラックを確実に停止 |

---

## 4. オフライン ASR パイプラインと字幕・翻訳連携

実装根拠: `src/python/engine/asr.py`

Whisper / Moonshine 互換の Encoder-Decoder ASR を Pure-NumPy で実行し、文字起こし・字幕生成・構造化翻訳へのハンドオフまでをオフラインで完結させる。

1. **無音・広帯域ノイズ VAD ガード（`is_silent_or_noise()`）**:
   - 既定で RMS < `0.008` を無音、20 ms フレーム活性率 < `5%` を無音、さらにスペクトル平坦度 ≥ `0.50` かつフレーム RMS 変動係数 ≤ `0.25` を定常広帯域ノイズと判定し、Whisper 特有の無音ハルシネーションを入口で防ぐ。
2. **30 秒超音声のチャンク分割（`chunk_audio_samples()`）**:
   - `MAX_CHUNK_SECONDS = 30.0` 秒・`DEFAULT_CHUNK_OVERLAP_SECONDS = 1.0` 秒の重複ウィンドウへ分割し、境界での語切れを防ぐ。
3. **繰り返しハルシネーション抑制と重複除去**:
   - デコード中のループを `detect_token_repetition_loop()` で検出し、テキスト後段で `suppress_hallucinated_text()`（フレーズ反復の縮約および zlib 圧縮率 `text_compression_ratio() > 2.4` の棄却）と `deduplicate_overlap_segments()`（タイムスタンプ単調増加の保証と重複キュー統合）を適用する。
4. **字幕出力・テキスト整形・翻訳連携**:
   - `decode_timestamp_segments()` でタイムスタンプ付き `AsrSegment` を構築し、`format_srt()` / `format_vtt()` で字幕化、`validate_subtitles()` で書式検証。
   - `postprocess_asr_text()` / `postprocess_asr_segments()` でフィラー除去（`strip_asr_fillers()`）と句読点復元（`restore_asr_punctuation()`）を実施可能。
   - `handoff_to_structured_translation()` により、`AsrTranscript` を `src/python/engine/structured_doc.py` の `translate_structured()` へ直接渡して字幕・議事録の一括翻訳へつなげられる。

---

## 5. 関連テストによる検証手順

```bash
export PATH="$PWD/.tmp/node26/bin:$PWD/.venv/bin:$PATH"

# 翻訳・音声入出力・録音/無音検出の TypeScript ユニットテスト
npx vitest run tests/unit/tts-paragraph-highlight-t2885.test.ts

# オフライン ASR（VAD・チャンク分割・ハルシネーション抑制・SRT/VTT・翻訳連携）の Python ユニットテスト
PYTHONPATH=src:src/python pytest -q tests/unit/ -k "asr or translation"
```
