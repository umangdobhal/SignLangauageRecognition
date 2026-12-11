# Real-Time Recognition — Implementation Notes / リアルタイム認識 実装メモ

On-device sign recognition on Apple Vision Pro. Two models run side by side on
the live hand-tracking stream. Bilingual reference (EN / 日本語).
Apple Vision Pro でのオンデバイス手話認識。2つのモデルをライブの手追跡ストリーム上で並行実行。英語・日本語の対訳リファレンス。

This is the second half of the app. Data collection is documented in
[`DATA_COLLECTION.md`](DATA_COLLECTION.md); this file covers the recognition path.
本書はアプリの後半（認識）を扱う。データ収集は [`DATA_COLLECTION.md`](DATA_COLLECTION.md) を参照。

---

## 1. What We Did / 実施内容

- **Added a recognition path alongside collection**, sharing the same 30 fps hand-tracking loop. Recognition never touches the CSV/recording path.
  **収集とは別に認識経路を追加**。同じ 30 fps の手追跡ループを共有し、CSV/記録経路には触れない。

- **Two models run at once** — a CNN and a LightGBM model — shown side by side so their predictions can be compared live on-device.
  **2モデルを同時実行** — CNN と LightGBM — を並べて表示し、実機で予測をライブ比較できる。

- **Both models exported to Core ML** so all inference is local (no network). CNN: TemporalCNN → Core ML. LightGBM: LightGBM → Core ML tree ensemble.
  **両モデルを Core ML に変換**し、推論はすべてローカル（ネット不要）。CNN: TemporalCNN → Core ML。LightGBM: LightGBM → Core ML ツリーアンサンブル。

- **Preprocessing reimplemented in Swift** to mirror each model's Python pipeline byte-for-byte (head-relative coords → interpolation → model-specific features). Normalization is intentionally NOT baked into the Core ML graph.
  **前処理を Swift で再実装**し、各モデルの Python パイプラインと同一に（頭部基準座標 → 補間 → モデル別特徴量）。正規化は意図的に Core ML グラフに含めない。

- **Rolling-window inference off the main actor.** Each classifier keeps a 90-frame (~3 s) buffer and runs every 5 frames (~6 Hz) on a background actor; only value types cross in/out, so the UI never blocks.
  **メインアクター外でのローリングウィンドウ推論。** 各分類器は 90 フレーム（約3秒）のバッファを保持し、5 フレームごと（約6Hz）にバックグラウンドで実行。値型のみ受け渡すため UI は固まらない。

- **Result gating + speech.** A prediction is shown only if it is not `Rest` and confidence ≥ 0.60. The CNN's result is spoken via `AVSpeechSynthesizer`; LightGBM is display-only so the two never talk over each other.
  **結果のゲートと音声。** `Rest` 以外かつ信頼度 0.60 以上のときのみ表示。CNN の結果を `AVSpeechSynthesizer` で読み上げ、LightGBM は表示のみ（音声の重複回避）。

---

## 2. Pipeline / パイプライン

```
Hand Tracking (30 fps)
   → 90-frame rolling window            ← per classifier / 分類器ごと
   → head-relative coords + interpolate ← shared preprocessing / 共通前処理
   → model-specific features
        CNN:      (90 × 164) z-scored sequence + 2 tracking masks
        LightGBM: (324) per-coord mean & std, median-imputed
   → Core ML (classLabel + probabilities)
   → gate (≠ Rest, confidence ≥ 0.60)
   → Text on screen (+ speech for CNN)
```

---

## 3. The Two Models / 2つのモデル

| | **CNN** | **LightGBM** |
|---|---|---|
| Type / 種別 | Temporal CNN | Gradient-boosted trees (1080) |
| Core ML | Neural network | Tree-ensemble classifier + softmax |
| Input / 入力 | `(1, 90, 164)` float32 sequence | `(324)` double feature vector |
| Features / 特徴量 | per-frame head-relative coords, z-scored, + 2 hand-tracking masks | mean & std of each of 162 head-relative coords over the window |
| Missing data / 欠損 | interpolate, then zero after z-score | interpolate, then **median-impute** (medians shipped in JSON) |
| Output key / 出力キー | `classLabel` / `classLabel_probs` | `classLabel` / `classProbability` |
| Speech / 音声 | Yes / あり | No (display only) / なし（表示のみ） |
| Reported / 報告値 | — | 80.8% acc, 0.806 macro-F1 (LOSO) |

Both classify the same 6 signs: **Hello, ThankYou, Yes, No, Help, Rest.**
両モデルとも同じ6サインを分類: **Hello, ThankYou, Yes, No, Help, Rest。**

> **Note on class order / クラス順の注意:** the labels are stored per model.
> CNN: `[Hello, ThankYou, Yes, No, Help, Rest]`. LightGBM (sklearn `LabelEncoder`,
> alphabetical): `[Hello, Help, No, Rest, ThankYou, Yes]`. The LightGBM model's saved
> `best_model.joblib` did **not** contain the encoder, so the mapping was
> recovered from `best_confusion_matrix.csv`.
> ラベルはモデルごとに保持。LightGBM の順序は `best_model.joblib` に無かったため
> `best_confusion_matrix.csv` から復元。

---

## 4. LightGBM → Core ML Conversion / 変換

Core ML has no LightGBM converter, so the model is rebuilt as a tree ensemble.
Core ML に LightGBM 変換器は無いため、ツリーアンサンブルとして再構築。

- **`coremltools` `TreeEnsembleClassifier`** built directly from the LightGBM dump: 180 boosting rounds × 6 classes = **1080 trees**, softmax post-transform, class index `i % 6`.
  LightGBM の dump から `TreeEnsembleClassifier` を直接構築: 180×6 = **1080 木**、softmax、クラス `i % 6`。
- **Median imputation kept in Swift**, not in the graph, so the tree ensemble only ever sees finite inputs (matches the training `SimpleImputer`).
  **中央値補完は Swift 側**に置き、ツリーには常に有限値のみ入力（学習時の `SimpleImputer` と一致）。
- **Parity verified:** Core ML vs the original LightGBM over 50 random inputs → **0 argmax mismatches, max probability delta 0.0** (bit-exact).
  **整合性検証:** 50入力で **argmax 不一致 0、確率差 0.0**（ビット一致）。

Run `python3 lightgbm/export_coreml.py` to regenerate `SignLGBM.mlpackage` + `sign_lgbm_norm.json`.
再生成は `python3 lightgbm/export_coreml.py`。

---

## 5. Files / ファイル

### Created / 作成

| File / ファイル | Purpose / 目的 |
|---|---|
| `SignClassifier.swift` | CNN rolling-window classifier: buffer, off-actor inference, gating, speech. / CNN 用分類器（バッファ・推論・ゲート・音声）。 |
| `SignPreprocessor.swift` | CNN preprocessing → `(90 × 164)` normalized window. / CNN 前処理 → 正規化ウィンドウ。 |
| `SpeechAnnouncer.swift` | Speaks a recognized sign once (`AVSpeechSynthesizer`). / 認識結果を1回読み上げ。 |
| `LGBMClassifier.swift` | LightGBM classifier, parallel to `SignClassifier`, display-only. / LightGBM 用分類器（表示のみ）。 |
| `LGBMPreprocessor.swift` | LightGBM preprocessing → 324 mean/std features + median imputation. / LightGBM 前処理 → 324特徴量＋中央値補完。 |
| `SignCNN.mlpackage`, `sign_cnn_norm.json` | CNN Core ML model + coord mean/std sidecar. / CNN の Core ML モデルと正規化サイドカー。 |
| `SignLGBM.mlpackage`, `sign_lgbm_norm.json` | LightGBM Core ML model + medians/labels sidecar. / LightGBM の Core ML モデルと中央値・ラベルのサイドカー。 |
| `cnn/export_coreml.py`, `lightgbm/export_coreml.py` | Model → Core ML export + parity tests (run off-device). / モデル→Core ML 変換と整合性テスト（実機外）。 |

### Modified (minimal) / 変更（最小限）

| File / ファイル | Change / 変更 |
|---|---|
| `HandTrackingRecorder.swift` | Own both classifiers; create/start/stop and feed each frame to both. / 両分類器を保持し、生成/開始/停止と毎フレーム供給。 |
| `ContentView.swift` | Recognition screen shows both models side by side (label + confidence). / 認識画面で2モデルを並列表示（ラベル＋信頼度）。 |

`SignClassifier.swift` / `SignPreprocessor.swift` were left untouched when adding the LightGBM model; the new preprocessor reuses their coordinate layout.
LightGBM 追加時に CNN の2ファイルは変更せず、座標レイアウトを再利用。

> The Core ML models (`.mlpackage`) and Swift files are picked up automatically by the Xcode 16 synchronized folder group — no project-file edits needed.
> `.mlpackage` と Swift ファイルは Xcode 16 の同期フォルダグループが自動取り込みするため、プロジェクトファイルの編集は不要。

---

## 6. On-Device Result / 実機での結果

Verified live on Apple Vision Pro.
Apple Vision Pro 実機で確認。

- **Both models load and infer in real time**, side by side, offline. / **両モデルが実機でリアルタイム推論**、並列・オフライン。
- **"Thank You"** → both agree (CNN 100%, LightGBM 98%). / **「Thank You」**は両者一致。
- **"No"** → CNN `No` 100%; LightGBM `Rest` 98% (models disagreed). / **「No」**は CNN 正解、LightGBM は `Rest`。
- **LightGBM label mapping confirmed correct** on-device (right words in the right place). / **LightGBM のラベル対応は実機で正しい**ことを確認。

### Known behavior / 既知の挙動

- **LightGBM can miss short signs.** It was trained on whole gestures but runs on a 90-frame rolling average, so a quick sign (e.g. `No`) can read as `Rest` when the window is mostly neutral frames. A shorter window (45–60) would make it more responsive.
  **LightGBM は短いサインを取りこぼすことがある。** 学習はジェスチャ全体だが実行は90フレームの移動平均のため、素早いサインは中立フレームに薄められ `Rest` に見えることがある。ウィンドウを短く（45〜60）すると応答性向上。

### Tuning knobs / 調整ポイント

| Knob / パラメータ | Where / 場所 | Effect / 効果 |
|---|---|---|
| `windowSize` (90) | each classifier | shorter = faster response, less context / 短いほど応答早・文脈少 |
| `inferenceStride` (5) | each classifier | larger = less compute, lower rate / 大きいほど軽量・低頻度 |
| `confidenceThreshold` (0.60) | each classifier | higher = fewer false positives / 高いほど誤検出減 |

---

## 7. Not Yet Measured / 未計測

- **Inference latency (ms)** — not yet timed on-device (an evaluation metric in the brief). / **推論遅延(ms)** 未計測。
- **Accuracy on live signing** — only spot-checked from the two screenshots above. / **ライブ精度** はスクリーンショットの確認のみ。
- **LightGBM short-window accuracy** — the 45–60 frame option is untested. / **LightGBM の短ウィンドウ精度** 未検証。
