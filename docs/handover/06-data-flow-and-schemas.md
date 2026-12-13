# Part 6. Complete data flow, structures and schemas

## 7.0 Overview

There is no database. Data moves between components as **in-memory Python objects** (NumPy arrays and pydantic models defined in `src/air/contracts.py`, `SCHEMA_VERSION = "0.2.0"`) and is persisted as **files** (JSONL, Parquet, CSV, YAML, joblib, ONNX, WAV).

```mermaid
flowchart LR
    MIC["Mic / WAV<br/>float32 PCM 16 kHz mono"] --> RING["RingBuffer<br/>30 s float32"]
    RING --> HOP["hop: ndarray[16000]"]
    HOP --> GATE["gated hop + muted_fraction"]
    GATE --> FE["FrontEnd"]
    FE --> OBS["Observation (pydantic)"]
    FE --> WIN["window audio ndarray[≤80000]"]
    OBS --> EM["EmoteTracker"]
    WIN --> EM
    EM --> ES["EmoteState (pydantic)"]
    ES --> FB["distress feedback float|None"] --> FE
    ES --> FC["GuardedForecaster"] --> ES2["EmoteState + Forecast"]
    ES2 --> SC["SafetyController"] --> SD["SafetyDecision"]
    SD --> HM["Hamilton"]
    ES2 --> HM
    HM --> HO["HamiltonOutput (dataclass)"]
    OBS & ES2 & SD & HO --> REC["flat record dict<br/>schema air.pipeline/1"]
    REC --> JSONL["runs/&lt;call&gt;.jsonl"] --> DASH["dashboard DataFrame"]
    REC --> PQ["runs/&lt;call&gt;.parquet"]
```

## 7.1 Audio

| Item | Format |
|---|---|
| Input sample rate | 16,000 Hz mono float32 in −1..1 (files of any rate/channels are resampled by `soundfile` + `scipy.signal.resample_poly`; the mic opens at 16 kHz or resamples) |
| Hop | 16,000 samples (1 s) |
| Window | last 5 s (80,000 samples) |
| VAD chunk | 512 samples (32 ms) |
| LLD frame | 10 ms step (openSMILE eGeMAPSv02 LLD level, 25 descriptors) |
| Encoder input | last 3 s, normalised to zero mean and unit variance |
| Muted samples | Gaussian comfort noise, std 1e-4 (about −80 dBFS) |

## 7.2 `Observation` (front end → EMOTE)

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | str | "0.2.0" |
| `call_id`, `seq`, `t` | str, int ≥ 0, float ≥ 0 | tick counter; end of window in seconds since call start |
| `window_s`, `hop_s` | float | 5.0, 1.0 |
| `is_speech` | bool | VAD speech in the latest hop |
| `silence_run_s` | float | current silence length |
| `response_latency_s` | float or None | latest borrower onset after an agent turn end |
| `gauges` | dict | six raw indicators: `f0` (Hz), `loudness` (sone), `speech_rate` (syl/s), `jitter`, `shimmer` (dB), `hnr` (dB); None if too little voicing |
| `gauge_z` | dict | the same six as baseline z-scores |
| `features` | dict[str, float] | ~125 window statistics (`<LLD>__mean/std/p20/p50/p80`), `<key>__bz` baseline z-scores, and extras (speech_rate, vad_voiced_ratio, voicing_fraction, pause_count, pause_mean_s, silence_run_s, awaiting_response_s, snr_db, noise_floor_db, dropout) |
| `quality` | `QualityFlags` | voiced_ratio, clipping_fraction, snr_db (plus further quality fields defined in contracts) |
| `audio_reliability` | float 0..1 | 0 unusable, 1 clean |
| `baseline_ready`, `baseline_frozen` | bool | baseline status this tick |

## 7.3 `EmoteState` (EMOTE → forecaster, controller, HAMILTON)

| Field | Type | Notes |
|---|---|---|
| `call_id`, `seq`, `t` | | as Observation |
| `arousal`, `valence` | float −1..1 | pretrained w2v2 outputs (primary) or LightGBM regressors (fallback) |
| `state` | enum calm / agitated / subdued_distress / uncertain | `uncertain` when confidence < 0.4 |
| `state_probs` | dict | the three classes scaled by confidence, plus `uncertain = 1 − confidence` |
| `distress_prob` | float 0..1 | calibrated, prior-shifted, smoothed |
| `confidence` | float 0..1 | calibrated P(correct) × discounts |
| `audio_reliability` | float 0..1 | copied from Observation |
| `baseline_ready` | bool | |
| `forecast` | `Forecast` or None | added by the forecaster |
| `evidence` | dict | top-3 gauges by |z| |
| `indicators` | `AcousticIndicators` | six `Indicator(value, z, unit)` + silence run + response latency |
| `detail` | `EmoteDetail` | dominance, 5-way probs, top, p_agitated, p_subdued, `unsupported = ("evasive", "cooperative")`, backend |

`Forecast`: `p_distress_5s/15s/30s`, optional `band_*` (10th to 90th percentile), `regime_probs` {stable, escalating, withdrawing}, `method`.

## 7.4 `SafetyDecision` and `HamiltonOutput`

- `SafetyDecision`: `call_id`, `t` (controller clock), `mode` (normal / deescalate / handoff), `mask` (`ActionMask.allowed`, a frozenset of actions), `rule` (`1_failsafe`, `2_distress`, `3_low_confidence`, `4_rising_risk`, `5_normal`, `hysteresis_hold`, `handoff_latched`), `reason` (text), `latched`, `emote_seq`, `triggers` (numbers that fired).
- Actions: `continue`, `slow_down_empathise`, `offer_restructuring`, `human_handoff`.
- `HamiltonOutput`: `t`, `mode`, `proposed` (or None if ranking failed), `executed`, `ranking` (scores per allowed action and the feature values), `explanation` (`text`, `suggested_line`, `source` = template / llm), `mode_changed`.

## 7.5 Tick record (`air.pipeline/1`), one per JSONL line and Parquet row

Columns, in order of `build_record`:

1. Identity and audio: `kind` ("tick" or "watchdog"), `schema`, `call`, `seq`, `t`, `wall_time`, `is_speech`, `muted_fraction`, `voiced_ratio`, `audio_reliability`, `snr_db`, `silence_run_s`, `response_latency_s`, `awaiting_response_s`, `baseline_ready`, `baseline_frozen`.
2. Six gauges and their z: `f0`, `f0__z`, `loudness`, `loudness__z`, `speech_rate`, `speech_rate__z`, `jitter`, `jitter__z`, `shimmer`, `shimmer__z`, `hnr`, `hnr__z`.
3. EMOTE: `pred`, `arousal`, `valence`, `distress_prob`, `confidence`, `backend`, `evidence` (JSON string), `p_calm`, `p_agitated`, `p_subdued_distress`, `p_uncertain`, `detail_top`, `dominance`, `detail_<5 classes>`, `p_distress_5s/15s/30s`, `emote_state` (full JSON).
4. `forecaster_active`.
5. Decision: `mode`, `rule`, `reason`, `latched`, `allowed` (comma-joined), `triggers` (JSON string).
6. HAMILTON: `script_step`, `proposed`, `executed`, `mode_changed`, `score_<action>`, `feat_<feature>`, `explanation`, `explanation_source`, `suggested_line`.
7. Label: `state_now` (from `<name>.labels.csv`, else null).
8. Timings: `frontend_ms`, `emote_ms`, `forecast_ms`, `safety_ms`, `hamilton_ms`, `total_ms`; and `baseline_committed`.

Non-finite floats are written as `null`. Watchdog rows have only identity and decision fields.

### Concrete example (abridged), real output

From `runner/sample/democall00_crema_1010.jsonl` in project files, tick 29. **This sample was recorded on 2026-12-12 before the calm-opening fix**, so it shows the old bug: label `calm`, but distress 0.89 and a latched handoff.

```json
{
  "kind": "tick", "schema": "air.pipeline/1", "call": "democall00_crema_1010", "seq": 29, "t": 30.0,
  "is_speech": true, "muted_fraction": 0.0, "voiced_ratio": 0.231, "audio_reliability": 0.950,
  "snr_db": 43.1, "silence_run_s": 0.85, "response_latency_s": 0.98,
  "baseline_ready": false, "baseline_frozen": true,
  "f0": 199.2, "f0__z": -1.72, "loudness": 0.231, "loudness__z": -1.32, "speech_rate": 2.70,
  "pred": "uncertain", "arousal": -0.44, "valence": -0.36, "distress_prob": 0.895, "confidence": 0.336,
  "backend": "w2v2", "p_calm": 0.049, "p_agitated": 0.079, "p_subdued_distress": 0.208, "p_uncertain": 0.664,
  "detail_top": "distressed", "p_distress_15s": 0.993, "forecaster_active": true,
  "mode": "handoff", "rule": "handoff_latched", "latched": true, "allowed": "human_handoff",
  "script_step": "reminder", "proposed": "human_handoff", "executed": "human_handoff",
  "feat_distress": 0.895, "feat_recency": 0.435, "feat_sustained": 1.0,
  "explanation_source": "template",
  "suggested_line": "I'd like to bring in one of my colleagues who can help with this personally. Please stay on the line.",
  "state_now": "calm",
  "frontend_ms": 42.4, "emote_ms": 209.1, "forecast_ms": 0.88, "safety_ms": 0.05, "hamilton_ms": 0.09, "total_ms": 252.6
}
```

## 7.6 Sidecar and output files

| File | Columns / content | Written by | Read by |
|---|---|---|---|
| `<name>.turns.csv` | `start,end` seconds of assistant speech | `democall`, user | half-duplex gate |
| `<name>.labels.csv` | `start,end,state` (calm / agitated / subdued_distress) | `democall`, user | `state_now` column, evaluation |
| `runs/<call>.jsonl` | tick records | `RecordSink` | dashboard, scripts |
| `runs/<call>.parquet` | tick records | `RecordSink.close` | evaluation |
| `runs/<folder>/all_ticks.parquet`, `summary.csv` | all calls; one row per call | `run_batch` | `air.evaluation.decisions` |
| `runs/live/<call>.log` | child stdout/stderr | dashboard | dashboard error box |
| `demo_calls/*.wav` + `spans.json` | locked demo calls, spans `[start, end, state]` per call | `air.evaluation.demo_calls` | demo, final scoring |

## 7.7 Training and evaluation data

| Path | Content |
|---|---|
| `data/raw/crema-d`, `data/raw/ravdess`, `data/raw/meld`, `data/raw/librispeech` | downloaded corpora (git-ignored) |
| `data/interim/emote/*_labels.csv` | clip id, speaker, corpus, emotion, intensity, mapped state, detail, weight |
| `data/interim/emote/*_egemaps.parquet` | one row per clip: window statistics + offline baseline z |
| `data/interim/emote/*_w2v2.npz` | A/D/V + 1024-d embeddings per clip |
| `data/interim/forecast/{calib,test}.parquet` | stitched-call ticks with EMOTE output and labels (`forecast.collect`) |
| `models/emote/*.joblib` | `Bundle` (heads, calibrators, PCA, feature column list, meta incl. `distress_rate_calib`) |
| `models/w2v2-msp-dim/model.onnx` | encoder |
| `config/forecast.yaml` | fitted emission parameters + rate prior |
| `eval/*.json`, `eval/*.md` | reports (committed) |

Models and raw data are **not in git**. They live on the laptop (`C:\Users\Dell\emo` and `Downloads`) and in project files `models/emote/`.

## 7.8 Privacy property of the data

Only acoustic features and numbers leave the front end. `tests/test_no_transcripts.py` parses every module under `src/air` and fails if any of a banned list of speech-recognition packages (whisper, faster_whisper, vosk, deepspeech, nemo, pocketsphinx, speech_recognition, assemblyai, deepgram) is imported. It does not inspect dependencies or network calls. Recordings themselves are WAV files and are personal data if real borrowers are recorded; today only acted corpora and team recordings exist.
