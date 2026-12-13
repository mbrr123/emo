# Part 4. Complete end-to-end workflow

## 5.0 Execution paths

AIR has six ways to run. They share the same per-tick chain (Section 5.2) wherever audio is involved.

| Path | Command | Clock | Watchdog thread | Models loaded | Used for |
|---|---|---|---|---|---|
| A. Live mic from the dashboard | `python -m air.dashboard` → Input "Microphone" → Start | wall clock (`time.monotonic`) | yes | yes, in the child | the demo |
| B. Paced replay from the dashboard | Input "Replay a recording" | wall clock | no | yes, in the child | demo fallback, rehearsal |
| C. Open a finished run | Input "Open a finished run" | none (slider) | no | **no** | stage fallback if the laptop struggles |
| D. Headless live mic | `python -m air.pipeline --mic [--control-port 7788]` | wall clock | yes | yes | integration with a TTS assistant |
| E. Fast replay / batch | `python -m air.pipeline call.wav` or `folder/` | call time (`obs.t`) | no | yes | evaluation, scoring labelled recordings |
| F. Offline training and evaluation | `air.emote.extract/train`, `air.forecast.*`, `air.evaluation.*` | n/a | no | some | building and measuring models |

```mermaid
flowchart TD
    U(["Operator"]) --> D{"Dashboard input"}
    D -->|Microphone| A["Path A: LiveRun.start(mic=True)<br/>child: air.pipeline --mic --control-port P"]
    D -->|Replay a recording| B["Path B: LiveRun.start(wav)<br/>child: air.pipeline file.wav --speed 1"]
    D -->|Open a finished run| C["Path C: RecordedRun(jsonl)<br/>no child, no models"]
    A --> T["per-tick chain (5.2) once a second"]
    B --> T
    T --> J["runs/live/&lt;call&gt;.jsonl (one line per tick)"]
    J --> V["dashboard polls JSONL every 1 s, redraws"]
    C --> V
    V --> STOP{"Stop pressed?"}
    STOP -->|mic| UDP["UDP 'stop' → clean shutdown → Parquet written"]
    STOP -->|replay| TERM["terminate() child"]
```

## 5.1 Before the first tick: start-up (Path A)

1. **Trigger.** Operator presses **Start** with Input = Microphone.
2. **`LiveRun.start`** (`live_proc.py`): creates `runs/live/`, picks a free UDP port, builds the command `python -m air.pipeline --mic --device <idx> --control-port <port> --call-id live-YYYYmmdd-HHMMSS --out runs/live --quiet [--egemaps-only]`, deletes any stale JSONL of that name, opens `runs/live/<call>.log` for stdout/stderr, and spawns the child with `PYTHONUNBUFFERED=1` (and `CREATE_NEW_PROCESS_GROUP` on Windows).
3. **Child: `air.pipeline.__main__.main`** parses arguments and calls `run_mic`, which constructs a `LiveCall`:
   - `load_config()` reads `config/audio.yaml`;
   - `RingBuffer(30 s × 16 kHz)`, `MicSource(ring, 16000, device)`;
   - `HalfDuplexGate(16000, holdoff_s=0.3, position=lambda: ring.written)`;
   - `CallPipeline.create(call_id, realtime=True, gate=gate, use_w2v2=..., forecast=True, llm=False)`:
     - `FrontEnd(call_id, cfg)` → `make_vad` (Silero; energy VAD if torch/model fails), `LldExtractor` (creates `opensmile.Smile(eGeMAPSv02, LowLevelDescriptors)`), `AdaptiveBaseline`;
     - `EmoteTracker.load()` → always loads `models/emote/emote_egemaps.joblib`; also loads `emote_w2v2.joblib` and creates an onnxruntime session on `models/w2v2-msp-dim/model.onnx` if both exist and `use_w2v2`;
     - `GuardedForecaster(ParticleForecaster(load_params()))` from `config/forecast.yaml` (if this fails it logs a warning and runs without a forecaster);
     - `SafetyController(load safety.yaml, call_id, now=monotonic())`;
     - `Hamilton(load hamilton.yaml, use_configured_backend=llm)`; with `llm=False` the explainer is disabled and returns templates;
   - `RecordSink(runs/live/<call>.jsonl, .parquet, keep=True)`; `SafetyLoop(controller, on_decision=_on_watchdog)`.
4. **`LiveCall.start`**: `controller.reset(call_id, monotonic())` (the startup grace clock starts now), `mic.start()` (opens a 16 kHz input stream, or the device's default rate with resampling), `watchdog.start()`, then the `air-pipeline` thread and, with a port, the `air-control` thread.
5. **Failure handling at start-up.** Missing bundles or encoder → exception in the child before the first tick → the dashboard shows "The pipeline stopped before its first tick" with the log tail. Mic cannot open → same. Models take 10 to 30 s to load on first start; the status line says so.

While the child loads, the controller is in `DEESCALATE` ("Awaiting first EMOTE update"); after `startup_grace_s` = 5 s without an update it goes to `HANDOFF`. In practice the controller is constructed after the models load, so the grace starts after loading.

## 5.2 The per-tick chain (numbered pipeline)

One tick = one 1 s hop of 16,000 samples. In live mode the `air-pipeline` thread blocks on `ring.wait_for(pos + 16000)` (timeout 3 s; a stalled source ends the loop and the watchdog takes over).

```mermaid
flowchart TD
    S0["0. Hop ready in ring<br/>iter_ring_hops"] --> S1["1. Half-duplex gate<br/>mute assistant speech + 0.3 s → comfort noise<br/>report agent turn ends"]
    S1 --> S2["2. Front end: VAD → LLDs → window stats →<br/>speech rate → pauses → quality → baseline → Observation"]
    S2 -->|exception| F1["report_fault → controller FAILSAFE"]
    S2 --> S3["3. EMOTE: encoder (3 s) → feature vector →<br/>heads → calibration → prior shift → smoothing →<br/>confidence → abstain? → EmoteState"]
    S3 -->|exception| F1
    S3 --> S3b["3b. Baseline feedback → FrontEnd.set_distress_feedback"]
    S3b --> S4["4. GuardedForecaster.attach → state.forecast (advisory)"]
    S4 --> S5["5. SafetyController.observe + tick → SafetyDecision<br/>(mode, mask, rule)"]
    F1 --> S5
    S5 --> S6["6. HAMILTON: features → rank inside mask →<br/>enforce() → executed action<br/>explanation on mode change (async)"]
    S6 --> S7["7. build_record → RecordSink: JSONL line (flushed)"]
    S7 --> S8["8. Dashboard poll → redraw"]
    WD["Watchdog every 0.25 s"] -.->|"tick(now)"| S5
```

### Stage 0. Hop acquisition

- **Trigger.** 16,000 new samples in the ring.
- **Component.** `air.pipeline.run.iter_ring_hops` (live / paced) or `iter_hops` (fast replay; a trailing partial hop is dropped).
- **In.** Ring buffer. **Out.** `(start_sample, hop)`.
- **Failure.** If the reader falls > 30 s behind, `Overrun` → skip to newest audio (logged). The front end's clock counts *processed* samples, so skipped audio is never seen and call time drifts behind wall time. Source stall > 3 s or close → loop ends.

### Stage 1. Half-duplex gate

- **Trigger.** Every hop. **Component.** `HalfDuplexGate.apply(hop, start)`, then `turn_ends_before(start + len)` → `FrontEnd.mark_agent_turn_end(t_end)`.
- **Transformation.** Samples inside any agent turn (or after its end by `holdoff_s` = 0.3 s; an open turn mutes to the end of the hop) become `N(0, 1)·1e-4`. Returns the muted fraction (0..1).
- **Where turns come from.** Live: `agent_start()`/`agent_end()` via `LiveCall` methods or UDP `start`/`end`. Replay: `<name>.turns.csv` (`start,end` seconds). No turns → nothing muted (the dashboard runs the mic with no assistant, so the gate is idle in today's demo).
- **Failure.** None expected; `add_turn` rejects end < start.

### Stage 2. Audio front end (`FrontEnd.process_hop`)

Inputs: the gated hop. Internal order (all inside one lock):

1. **Window.** Append the hop to a deque; keep the last 5 s (`window_s`) as `window`. `now = processed_samples / 16000`.
2. **VAD.** `vad.process(hop)` → one probability per 512-sample chunk (32 ms). `SpeechSegmenter.push` applies hysteresis: enter speech after `min_speech_s` (0.10 s, ~3 chunks) at p ≥ 0.5; leave after `hangover_s` (0.30 s, ~10 chunks) at p < 0.35. It back-labels the onset chunks as speech, records onsets, the last speech end, and response latency (onset − pending agent turn end; 0 on barge-in).
3. **LLDs.** `LldExtractor.push(hop)` runs openSMILE on `[last 0.5 s context + hop]`, keeps only frames starting inside the new hop, appends them (10 ms frames, kept for 5 s). `window(win_start)` returns `(times, frames[n, 25])`.
4. **Speech mask on the LLD grid.** Each frame centre is mapped to its VAD chunk. `voiced = F0 > 0`. `is_speech` = any speech frame in this hop. `voiced_ratio` = share of speech frames in the window. `silence_run_s` = 0 while in speech (including the hangover), else time since the last confirmed speech end (or since call start if nobody spoke yet).
5. **Intensity.** 25 ms RMS frames on the same 10 ms grid, in dB re full scale.
6. **Window statistics** (`aggregate`): for each of the 25 LLDs, mean, std, p20, p50, p80 over speech frames (voiced speech frames for `*_sma3nz` descriptors: F0, jitter, shimmer, HNR, formants…), only if ≥ 10 frames (100 ms). Keys like `F0semitoneFrom27.5Hz_sma3nz__mean`.
7. **Speech rate** (`speech_rate`): smoothed intensity peaks inside speech, above `max(median + 0, p99 − 25 dB)`, voiced within ±20 ms, ≥ 100 ms apart, separated by a ≥ 2 dB dip → syllable nuclei; rate = nuclei / seconds of speech (articulation rate). `None` if < 0.5 s of speech.
8. **Quality** (`assess`): clipping fraction (|x| ≥ 0.99), dropout (hop RMS < 1e-5 → reliability 0), SNR (mean speech power / median non-speech power), noise floor (10th percentile frame), F0 confidence (voicing share × pitch continuity). Reliability = (1 − clip term) × noise-floor term × SNR term × (0.5 + 0.5 × F0 confidence), each linear between configured bad/good points.
9. **Six raw gauges** in baseline units (F0 in semitones; loudness in sone; speech rate; jitter; shimmer dB; HNR dB), set to `None` if `voiced_ratio < 0.15`.
10. **Extras** added to `features`: `speech_rate`, `vad_voiced_ratio`, `voicing_fraction`, `pause_count`, `pause_mean_s` (internal pauses ≥ 0.2 s), `silence_run_s`, `awaiting_response_s`, `snr_db`, `noise_floor_db`, `dropout`.
11. **Baseline update** (`AdaptiveBaseline.update`, Part 5.2): z-scores for the six gauges and for every window statistic, computed against the baseline *before* this tick; then freeze reasons; then pending-queue commit/rollback. Feature z-scores are written into `features` as `<key>__bz`.
12. **Observation** built with `gauges` (F0 converted back to Hz for display), `gauge_z`, `features`, quality, reliability, `baseline_ready`, `baseline_frozen`.

- **Out.** `Observation` (+ `window_audio()` for EMOTE). Per-stage timings in `last_stage_ms`.
- **Next.** Always EMOTE.
- **Failure.** Any exception → `CallPipeline._fault("audio front end: …")` → `controller.report_fault` → the tick returns `None` (no record) and the controller is now in permanent fail-safe for the call (faults are sticky). Bad audio is *not* an exception: it lowers reliability.

### Stage 3. EMOTE (`EmoteTracker.update`)

1. **Enough speech?** `enough = vad_voiced_ratio ≥ 0.15 and any window statistics exist`. Before the first estimate of the call, also require `voiced_ratio × 5 s ≥ 1.5 s` of speech.
2. **If enough → `_infer`:**
   - If the w2v2 bundle and encoder are loaded and audio was passed: run the encoder on the last 3 s (normalised to zero mean/unit variance) → arousal, dominance, valence (−1..1) and a 1024-d embedding. Clips < 0.5 s return `None` → eGeMAPS bundle.
   - eGeMAPS columns from `obs.features`; baseline z columns (`__bz`) **set to NaN until `baseline_ready`**.
   - wav2vec2 deltas (A/D/V and embedding minus the median of this caller's accepted ticks) only once ≥ 3 accepted ticks exist and the baseline is ready; the current tick is added to that reference *after* use, and only if `is_speech and not baseline_frozen`.
   - `Bundle.matrix` → `Bundle.predict`: state probabilities (LightGBM, temperature-scaled), distress (LightGBM → isotonic; then, for w2v2, blended 75/25 in standardised log-odds with a 3-weight logistic on A/D/V and Platt-calibrated), confidence (isotonic map from top state probability to P(correct)), arousal/valence (pretrained outputs as-is for w2v2; LightGBM regressors for eGeMAPS), dominance, detail probabilities.
3. **Prior shift.** `distress` log-odds − logit(training base rate from bundle meta `distress_rate_calib`) + logit(0.25).
4. **Smoothing.** EMA with weight 0.5 for the newest tick on state probabilities, A/V, distress, detail, dominance.
5. **Confidence.** `p_correct × min(1, voiced/0.4) × min(1, reliability/0.6) × (1 if baseline ready else 0.85) × (1 if w2v2 else 0.9)`, then EMA.
6. **If not enough speech.** Hold the last estimate; confidence × 0.97^dt.
7. **State.** Nothing heard yet → `uncertain`, distress 0, confidence 0. Otherwise top of calm/agitated/subdued if confidence ≥ 0.4, else `uncertain`. `state_probs` = probs × confidence, plus `uncertain` = 1 − confidence.
8. **Evidence.** Top 3 `gauge_z` by absolute value. **Indicators** from the Observation. **Detail** (5-way, dominance, p_agitated, p_subdued, backend).

- **Out.** `EmoteState`.
- **Stage 3b. Baseline feedback.** `baseline_feedback(state)` returns `None` before the baseline is ready or if the state is `uncertain`; otherwise `max(distress_prob, (p_agitated + p_subdued) / (sum of known state probs))`. The front end freezes its baseline when this is ≥ 0.5.
- **Failure.** Exception → fault (sticky handoff); `state` stays `None` for this tick.

### Stage 4. Forecast (advisory)

- **Component.** `GuardedForecaster.attach(state)` → `ParticleForecaster.update(state, t)`.
- **Processing.** Predict step for `dt`; if `audio_reliability ≥ 0.3`, weigh by y = (logit distress, arousal), resample if ESS < 50%; else predict-only. Horizon probabilities, bands, regime probabilities (Part 5.4).
- **Out.** The same `EmoteState` with `forecast` set (`model_copy`), or unchanged.
- **Failure.** Exceptions, non-finite or out-of-range values → `None`, failure count +1; > 50 ms counts as a failure too; after 3 consecutive failures the guard disables itself for the call. **Never reports a fault**: a broken fallback is not a reason to hand off.

### Stage 5. Safety controller

- **Calls.** `observe(state, now)` (if a state exists), then `tick(now)`. `now` is `obs.t` in fast replay, `time.monotonic()` otherwise. The watchdog thread also calls `tick(monotonic)` every 0.25 s in mic mode.
- **observe.** Re-validates the state (type, finiteness and ranges of arousal, valence, distress, confidence, reliability; seq present), checks call id; any problem → sticky fault. A repeated or older `seq` is ignored (does not refresh the staleness clock). Updates the distress k-of-n history, low-reliability and low-confidence timers (confidence timer only when `baseline_ready`).
- **tick → rules (first match wins):**
  1. **FAILSAFE → HANDOFF**: a fault; no update within 5 s of start (before that: DEESCALATE "Awaiting first EMOTE update"); last update older than 2.5 s; reliability < 0.3 for ≥ 10 s.
  2. **DISTRESS → HANDOFF**: distress ≥ 0.7 in ≥ 3 of the last 5 updates.
  3. **LOW_CONFIDENCE → HANDOFF**: confidence < 0.4 for ≥ 15 s with the baseline ready.
  4. **RISING_RISK → DEESCALATE**: distress ≥ 0.4 (or, only under `deescalate_only`, forecast p15 ≥ 0.5).
  5. **NORMAL** otherwise; "clear" if distress < 0.3 (and p15 < 0.35 under `deescalate_only`).
- **Commit with hysteresis.** Stricter or equal → apply now. Less strict → only after 10 s continuously "clear" (else rule `hysteresis_hold`). HANDOFF latches (`latch_handoff: true`) → rule `handoff_latched` for the rest of the call. First real update after start is applied directly (no dwell from the startup hold).
- **Out.** `SafetyDecision(mode, mask = MODE_MASKS[mode], rule, reason, triggers, latched, emote_seq)`.
- **Failure.** `tick` never raises; an internal exception → forced HANDOFF with rule FAILSAFE.

### Stage 6. HAMILTON

- **Component.** `Hamilton.step(decision, state, script_step, now=obs.t)`.
- **Script step.** `scripted_step(t)`: greeting < 10 s, identity_check < 20 s, reminder < 35 s, payment_discussion < 60 s, negotiation < 90 s, closing after. A stand-in for a real dialogue manager.
- **Features.** distress (missing state → 1.0, pessimistic), forecast_rise (p15 − distress, 0 if no forecast), recency (`exp(−s since last de-escalation start / 30)`), uncertainty (only once the baseline is ready), trend and sustained over the last 10 s of EMOTE updates (≥ 3 points; placeholder states with confidence 0 skipped).
- **Ranking.** Score each *allowed* action: bias + Σ weight × feature + step bonus. Sort by score, ties to the stricter action.
- **Enforce.** `executed = enforce(mask, best)`; any exception in ranking → `proposed=None` → strictest allowed.
- **Recency stamp.** When the mode newly becomes DEESCALATE, or the executed action newly becomes SLOW_DOWN.
- **Explanation.** If the mode changed: build an identifier-free context, return the template immediately; if an LLM backend is configured, ask it in a background thread (3 s timeout), validate the JSON, discard banned phrases or stale generations.
- **Out.** `HamiltonOutput(proposed, executed, ranking, explanation, mode_changed)`.

### Stage 7. Record

- `build_record(...)` flattens Observation, EmoteState, forecast, decision, HAMILTON output, label (if a labels file exists), timings and the full `EmoteState` JSON into one dict (non-finite numbers → `null`). `baseline_committed` is added (how many ticks joined the baseline this tick).
- `RecordSink.write` appends to memory and writes one JSON line, **flushed**, so the dashboard can tail it.
- On close: Parquet of all tick records.
- **Watchdog records.** In mic mode, if the mode changes while the pipeline has produced nothing for > 1.5 s, a `kind: "watchdog"` row is written.

### Stage 8. Presentation

- The dashboard fragment runs every second: `LiveRun.poll()` reads new complete lines from the saved byte offset (partial last line kept for next time), keeps the last 1,800 records, and redraws. The status line shows display lag (`now − wall_time` of the last record).

### Stage 9. End of call and handoff

- **Stop pressed (mic).** UDP `stop` → `_stop` set → loop exits → `LiveCall.stop()` stops the mic (closes the ring), joins threads, stops the watchdog, waits ≤ 1 s for an in-flight explanation, closes the sink (Parquet written). Falls back to `terminate()` / `kill()` after 8 s.
- **Stop pressed (replay).** `terminate()`; the Parquet is not written for a killed replay (the JSONL is complete up to the last tick).
- **"Human handoff".** Today, handoff is a mode and an executed action in the record and on screen. **There is no telephony integration** that transfers a call. A speaking assistant would read `executed` and stop; that assistant is deferred.

## 5.3 Error handling summary

| Failure | Detected by | Result | Time to handoff |
|---|---|---|---|
| Front end raises | `CallPipeline` try/except | fault → FAILSAFE, latched | next tick (≤ 1 s) |
| EMOTE raises | same | same | ≤ 1 s |
| EMOTE returns NaN / out of range / wrong type / wrong call id | `SafetyController.observe` → `validate_state` | fault → FAILSAFE | next tick |
| Pipeline thread hangs or dies | staleness (2.5 s) evaluated by the watchdog every 0.25 s | FAILSAFE | ≤ 2.75 s (tested ≤ 3 s) |
| No first EMOTE update | startup grace 5 s | FAILSAFE | 5 s after controller start |
| Mic delivers digital silence | dropout → reliability 0 | after 10 s low reliability → FAILSAFE | 10 s |
| Forecaster raises / NaN / slow | `GuardedForecaster` | forecast dropped; disabled after 3 | never hands off |
| Ranker raises | `Hamilton.step` | `enforce(None)` → strictest allowed | none (stricter action) |
| LLM slow / down / garbage | `Explainer` | template kept, status `timeout`/`error`/`rejected` | none |
| Controller internal error | `tick` try/except | forced HANDOFF | immediate |
| Dashboard child dies before first tick | `status_line` | log shown | n/a |

## 5.4 Path E: batch evaluation of labelled recordings

1. Put `call.wav`, optional `call.turns.csv` (`start,end`) and `call.labels.csv` (`start,end,state` with state ∈ calm / agitated / subdued_distress) in a folder.
2. `python -m air.pipeline folder/ --out runs/x` → `run_batch` loads `EmoteTracker` once, runs `run_file` per recording as fast as possible (controller on call time), writes `<call>.jsonl/.parquet`, `all_ticks.parquet`, `summary.csv` (ticks, x real time, backend, baseline ready time, first de-escalate and handoff times, mode shares, executed counts, max distress, muted seconds, tick p50/p95, and with labels: continue-while-distressed and handoff-while-calm).
3. `python -m air.evaluation.decisions --ticks runs/x/all_ticks.parquet` scores the decisions with speaker-level CIs.

## 5.5 Path F: model building and evaluation

```mermaid
flowchart LR
    F1["air.emote.fetch model crema ravdess"] --> F2["air.emote.extract<br/>every clip through FrontEnd + W2v2Encoder"]
    F2 --> F3["data/interim/emote/<br/>*_labels.csv, *_egemaps.parquet, *_w2v2.npz"]
    F3 --> F4["air.emote.train [--augment dir]<br/>split by actor, drop locked speakers,<br/>fit 5 variants, ship 2"]
    F4 --> F5["models/emote/emote_w2v2.joblib<br/>models/emote/emote_egemaps.joblib<br/>eval/emote_report.json"]
    F5 --> F6["air.emote.report → emote_report.md"]
    F5 --> F7["air.emote.benchmark --channel telephone|clean"]
    F5 --> F8["air.forecast.collect --split calib|test<br/>stitched calls through FrontEnd+EMOTE"]
    F8 --> F9["air.forecast.fit calib.parquet → config/forecast.yaml"]
    F9 --> F10["air.forecast.compare → forecast_report.md"]
    F8 --> F11["air.evaluation.decisions → decision_report.md"]
    F5 --> F12["air.evaluation.calm_calls (LibriSpeech) → calm_calls_report.md"]
    F5 --> F13["air.evaluation.demo_calls → 5 locked demo WAVs + spans.json"]
```

Key properties of Path F:

- **Training/serving match.** `extract` runs each clip through the same `FrontEnd` the live system uses (clip padded to whole hops; last tick's features kept), so heads see the same feature definitions.
- **Offline baseline stand-in.** Clips have no "call", so `offline_baseline_z` computes each clip's z-scores against the same speaker's *other* neutral clips with the live formula (median/MAD, floor, ±6 clip). 15% of training rows get their baseline columns blanked to mimic "baseline not ready".
- **Speaker splits.** CREMA-D actors shuffled with seed 0: 20% test, 15% calibration, rest train; then locked actors removed from train. RAVDESS never trained on.
- **Locked set enforcement.** `holdout.assert_clean` is called on train and calibration speakers; any locked speaker raises `RuntimeError`.
