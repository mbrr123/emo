# Part 7. Exhaustive feature inventory

Status vocabulary (see the index): **Done** = in code and covered by tests or a measured run; **Partial** = in code but with a known gap; **Experimental** = runs, but measured as not good enough to rely on; **Planned** = agreed, not in code; **Deferred** = agreed to postpone; **Abandoned** = dropped. "PR" = where the code lives; **none of PRs #3 to #10 is merged into `main` yet** (PR #1 audio front end and PR #2 safety controller are merged).

## 8.0 User-visible features, end to end

The tables from 8.1 onward list every feature with its status. This section first walks through the features a person actually touches, with what happens behind them.

| Feature | How the user interacts | Behind the scenes (functions) | Output | Status and limits |
|---|---|---|---|---|
| **Live microphone call** | Dashboard sidebar: Input = Microphone, pick device, Start; talk; Stop | `live.py` → `LiveRun.start(mic=True)` → child `air.pipeline --mic` → `run_mic` → `LiveCall` → `CallPipeline.step` per second; `LiveRun.poll` tails JSONL | live panels, `runs/live/<call>.jsonl/.parquet/.log` | Implemented (PR #8, #9). Tested on the laptop in the EMOTE detail view only. Models take 10 to 30 s to load |
| **Replay a recording** | Input = Replay, choose a file from `demo_audio/` or `runs/uploads/`, or upload a WAV; Start | child `air.pipeline <wav> --speed 1` (wall-clock paced) | same as live | Implemented. Upload name used as given (Part 8 FE1) |
| **Open a finished run** | Input = Open a finished run, choose a JSONL, move the slider | `RecordedRun` reads the JSONL; no models | redrawn screens at any tick | Implemented (PR #9). Stage fallback |
| **Full call view** | View = Full call | `call_view.py`: EMOTE card and gauge, forecast 5/15/30 with bands and regime, safety gate (mode, rule, allowed-action chips, watchdog), HAMILTON (action, explanation, suggested line, scores), timeline with state/gate/action lanes | one screen | Implemented, cloud-tested only (Playwright) |
| **EMOTE detail view** | View = EMOTE detail | the earlier PR #8 screen: state, distress, confidence, six indicators with z, A/V | one screen | Implemented, tested on the laptop |
| **Fallback backend toggle** | sidebar checkbox (eGeMAPS only) | adds `--egemaps-only` | faster, less accurate EMOTE | Implemented |
| **Mic check** | `miccheck.bat` or `python -m air.dashboard.miccheck` | lists devices, records, reports peak/RMS dBFS, flags quiet or clipping | console report, optional WAV | Implemented |
| **Self test** | `python -m air.dashboard.selftest` (also run by setup) | loads openSMILE, Silero, ONNX, bundles; checks scikit-learn version; times the encoder; runs 12 s through the pipeline | pass/fail with timings | Implemented |
| **Headless runner** | `python -m air.pipeline …` | `run_file` / `run_batch` / `run_mic` | JSONL, Parquet, `summary.csv`, console lines | Implemented (PR #6) |
| **Supervisor explanation** | read on screen when the mode changes | `Explainer`: template at once; LLM only with `--llm` (not passed by the dashboard) | `explanation`, `suggested_line` | Template implemented; LLM unverified |
| **Human handoff** | shown as mode HANDOFF and action `human_handoff` | controller rule + `enforce` | on-screen state and record | Implemented as a decision only; no call transfer exists |

Invisible but essential: the half-duplex gate, the personal baseline, abstention, the safety watchdog, the forecaster guard, JSONL flushing, the holdout guard and the no-transcript test (all below).

## 8.1 Audio front end

| Feature | Status | PR | Evidence / notes |
|---|---|---|---|
| Mic capture (sounddevice), resampling, ring buffer with overrun | Done | 1, 6 | `audio/sources.py`, `ring.py`, tests `test_audio_ring_sources.py` |
| File source, real-time pacing | Done | 1, 6 | `FileSource`, `--speed` |
| Silero VAD with hysteresis, energy VAD fallback | Done | 1 | `test_audio_vad.py` |
| eGeMAPSv02 LLDs per hop, window stats | Done | 1 | `test_audio_frontend.py` |
| Six acoustic indicators (F0, loudness, speech rate, jitter, shimmer, HNR) with z | Done | 4 | restored explicitly per MBRR's 12-12 decision; in `EmoteState.indicators` and the dashboard |
| Speech rate (syllable nuclei) | Done | 1 | `speech_rate.py` |
| Pauses, silence run, response latency, awaiting response | Done | 1, 6 | latency needs agent turn ends |
| Audio quality and reliability (clipping, SNR, noise floor, F0 confidence, dropout) | Done | 1 | `quality.py` |
| Adaptive per-call baseline with freeze, commit delay, re-anchor guard | Partial | 4, 7 | 48% contamination unchanged (open) |
| `MicSource.status_errors` feeding the quality monitor | Partial | 1 | counted, never read (Part 8) |
| Window length sweep (3/5/8 s) | Deferred | | only if slack |

## 8.2 EMOTE

| Feature | Status | PR | Notes |
|---|---|---|---|
| wav2vec2 A/D/V + embedding via ONNX | Done | 4 | `encoder.py` |
| 3-class state head + uncertain abstention | Done | 4 | |
| 5-way detail head (calm/stressed/angry/distressed/resigned) | Done (weak) | 4 | macro-F1 0.575; display only |
| Evasive / cooperative states | Abandoned | | deliberately unsupported (no lexical content); listed in `EmoteDetail.unsupported` |
| Calibrated distress probability + 25% pretrained blend | Done | 7 | |
| Calibrated confidence with discounts | Done | 4 | |
| Distress prior shift (0.25) | Done | 7 | chosen on LibriSpeech fit half |
| First-estimate minimum speech 1.5 s | Done | 7 | calm-opening fix |
| eGeMAPS-only fallback bundle | Done | 4 | `--egemaps-only` and dashboard toggle |
| Phone-band augmentation retrain | Done | 7 | shipped |
| Telephone / clean benchmark CLI | Done | 4, 7 | reports partly stale |
| MELD real-speech benchmark | Done (result weak) | 7 | AUROC ~0.63 to 0.66 |
| LibriSpeech calm-call false-handoff check | Done | 7 | `calm_calls_report.md` |
| Generalisation retrain (running 2026-12-12 night in "Apply component decisions to EMOTE") | **In progress** | | outcome not known when this was written; check that thread |
| Recalibration on team recordings | Planned | | needs the team's 20 to 30 min role-play recordings, not yet recorded as far as the threads show |
| Separate anger from distress | Planned (consider) | | risk 6 in the demo plan |

## 8.3 Forecasting

| Feature | Status | PR | Notes |
|---|---|---|---|
| Particle filter, 5/15/30 s, bands, regimes | Experimental | 5 | worse than persistence; advisory only |
| Guard (budget, validation, auto-disable) | Done | 5 | `test_failsafe_pipeline.py::test_broken_forecaster_changes_no_decision` |
| Persistence and EWMA baselines | Done | 5 | used in `compare` |
| Logistic forecaster | Planned, not implemented | | named only in `Forecast.method` |
| Forecast policy `deescalate_only` | Done, off | 2 | config switch; default `advisory` |
| Synthetic Monte Carlo dataset as validation | Abandoned | | MBRR: "keep the monte carlo prediction as fallback"; synthetic data for tests only |

## 8.4 Safety controller

| Feature | Status | PR | Notes |
|---|---|---|---|
| Five-rule cascade, hysteresis, latch | Done | 2 | merged |
| Watchdog thread (`SafetyLoop`) | Done | 2 | mic mode only |
| State validation, call-id check, stuck-seq | Done | 2 | |
| Import allow-list (no model imports) | Done | 2 | `test_safety_isolation.py` |
| Hypothesis property tests | Done | 2 | default 300 examples; 10,000 profile exists, not recorded as run |
| "Don't latch handoff before baseline ready" | Planned only if needed | | ask MBRR first |

## 8.5 HAMILTON

| Feature | Status | PR | Notes |
|---|---|---|---|
| Linear ranker inside the mask, ties to stricter | Done | 3 | |
| Temporal context (trend, sustained), confidence/reliability input | Done | 4 | per 12-12 decision |
| Recency lock-in bug fix | Done | 7 | |
| Script-step bonuses with time-based stand-in script | Partial | 3, 6 | no real dialogue manager |
| Template explanations and suggested lines | Done | 3 | |
| Async Qwen3 explanation (Ollama / llama.cpp) | Superseded when the agent is on | 3 | templates only while the HAMILTON agent runs (one local model) |
| Tool-using HAMILTON agent (Qwen3, Ollama tools) | Implemented | 12 | real Qwen3-4B in the cloud; validated proposals; MOCK account/policy; see docs/agents.md |
| Handoff briefing agent | Implemented | 12 | template brief always; Qwen3 brief when available |
| Agent trace panel (dashboard) | Implemented | 12 | `agent_events` per tick record |
| Learned action policy | Not planned | | weights are hand-set |

## 8.6 Pipeline and runner

| Feature | Status | PR | Notes |
|---|---|---|---|
| `air.pipeline` CLI: file, folder, mic | Done | 6 | |
| Half-duplex gate with comfort noise | Done | 6 | measured 0/20 vs 20/20 in-turn ticks reach EMOTE |
| UDP control (start/end/stop) | Done | 6 | localhost, unauthenticated |
| JSONL + Parquet records, summary.csv | Done | 6 | |
| Fault isolation (front end, EMOTE) → handoff | Done | 6, 10 | sticky |
| Stitched test calls (`democall`) | Done | 6 | tuning only |
| Locked demo calls + holdout enforcement | Done | 7 | not scored yet |
| Scripted voice assistant (TTS) driving the gate | Deferred | | MBRR deferred until the calm-opening fix; fix has landed, MBRR to decide |
| Telephony integration / real transfer | Not planned for the hackathon | | |

## 8.7 Dashboard

| Feature | Status | PR | Notes |
|---|---|---|---|
| Streamlit app with live mic / replay child process | Done | 8 | tested on the laptop (EMOTE detail view) |
| EMOTE detail view | Done | 8 | |
| Full call view (EMOTE, forecast, gate, HAMILTON, timeline) | Done (cloud-tested only) | 9 | not yet run on the laptop |
| Open a finished run (no models) | Done | 9 | stage fallback |
| Mic check and self test tools | Done | 8 | |
| Windows setup and launch scripts | Done | 8 | install took ~27 min |

## 8.8 Evaluation and repo

| Feature | Status | PR | Notes |
|---|---|---|---|
| EMOTE report with speaker CIs | Done | 4, 7 | |
| Decision-quality harness (oracle vs EMOTE, v1 vs v2) | Done | 7 | measures no-forecast HAMILTON (Part 8) |
| Forecast comparison | Done | 5 | |
| Locked final-test scoring (Day 3) | Planned | | once only |
| Decision-quality table separate from forecast for the judges | Planned (Day 3) | | |
| README, docs, CI (ruff + pytest on 3.11/3.12) | Done | 10 | |
| `ruff format` | Deferred | | after stack merges |
| LICENSE | Deferred | | team choice; non-commercial dependencies |
| Rehearsal, code freeze | Planned (Day 3) | | |
