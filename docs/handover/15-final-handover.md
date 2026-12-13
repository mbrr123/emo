# Part 15. Final project handover

Written 2026-12-12 evening IST from the PR #10 branch (`claude/project-thread-xjuhwu`, commit `f478687`). Details and evidence are in Parts 1 to 14; this part is the summary you can work from.

## 1. What the project is

**AIR Assistance** (team ThatGPT, Perfios x Techfest IIT Bombay hackathon, debt-collections track) is a voice-only safety layer for an automated debt-collection call. It listens to *how* the borrower speaks (pitch, loudness, speech rate, voice quality, pauses), never *what* they say, estimates their emotional state every second against their own baseline, and constrains what the collection agent may do next, handing the call to a human when the borrower is distressed or when the system cannot trust its own reading.

## 2. What it currently does

Given a microphone or a WAV file, once per second it: mutes the assistant's own speech (if turns are reported); detects speech; extracts eGeMAPS features and six named indicators; updates a per-call baseline; runs wav2vec2 + LightGBM heads to get calm / agitated / subdued-distress probabilities, a calibrated distress probability and a confidence (or abstains); forecasts distress at 5/15/30 s (advisory); decides a safety mode (NORMAL / DEESCALATE / HANDOFF) with deterministic rules; ranks the allowed agent actions (continue / slow down and empathise / offer restructuring / human handoff); explains the choice in text; writes one record per second; and shows it on a Streamlit dashboard. Everything runs locally on a laptop.

## 3. What has actually been implemented

- **Merged on `main`:** audio front end (PR #1), deterministic safety controller with property and fault tests (PR #2).
- **Implemented on open PRs, tested (207 tests pass):** HAMILTON ranker and explainer (#3); EMOTE models, calibration, evaluation (#4); guarded particle-filter forecaster (#5); end-to-end runner with half-duplex gate and records (#6); component decisions and accuracy fixes, decision evaluation, locked test set, phone-band retrain (#7); live screen and Windows one-click setup (#8); full call dashboard and finished-run fallback (#9); README, docs, CI, lint, fail-safe tests (#10).
- **Installed and run on MBRR's Windows laptop:** the PR #8 setup (live tick p50 ~520 ms).

## 4. What is partially implemented

- Adaptive baseline (contamination still 48%).
- Calm-opening behaviour (only 33% of calm intros stay NORMAL; 17% of held-out LibriSpeech calm calls hand off).
- LLM agents (PR #12): tool-using HAMILTON agent, handoff briefing agent and agent trace panel; run against a real Qwen3-4B in the cloud; enabled from the dashboard; decision quality of the agent not evaluated; laptop latency to be measured with `python -m air.hamilton.agentbench`.
- Script steps (time-based stand-in, no dialogue manager).
- Forecaster (works, but worse than persistence; advisory).
- Full call view (cloud-tested, not run on the laptop).
- Generalisation retrain (**in progress tonight**; ship only if net better).

## 5. What remains to be built

Merging the PR stack; retrain outcome and refreshed reports; laptop update and Full-call-view check; team role-play recordings and recalibration; decision on the scripted voice assistant (TTS); decision-quality table for the judges; locked-set scoring (once); rehearsal and code freeze; `ruff format`; LICENSE. After the hackathon: real-call calibration, telephony transfer, multi-call service, security for real data, commercial licences.

## 6. Current architecture

```mermaid
flowchart LR
    A["Mic / WAV"] --> G["Half-duplex gate"] --> FE["Front end<br/>VAD · eGeMAPS · indicators · quality · baseline"]
    FE -->|Observation| EM["EMOTE<br/>wav2vec2 ONNX + LightGBM heads<br/>calibrated distress, confidence, abstain"]
    EM -->|distress feedback| FE
    EM -->|EmoteState| FC["Forecaster (advisory, guarded)"]
    FC --> SC["Safety controller<br/>deterministic rules, watchdog, latch"]
    SC -->|mode + mask| HM["HAMILTON<br/>linear ranker inside mask → enforce"]
    HM -.->|mode change, optional| LLM["local Qwen3 (explanation only)"]
    HM --> R["JSONL/Parquet record"] --> D["Streamlit dashboard"]
```

Two processes on one machine: Streamlit UI and a pipeline child, linked by a tailed JSONL file and a localhost UDP control port. No database, no auth, no server.

## 7. Complete technology stack (short form)

Python 3.10+ (3.12 on the laptop) · NumPy, SciPy, pandas, pyarrow · pydantic v2 · PyYAML · openSMILE 2.6 (eGeMAPSv02) · Silero VAD 6.3 on torch (CPU) · sounddevice, soundfile · onnxruntime 1.32 running audEERING wav2vec2-large-robust-12 MSP-dim · LightGBM 4.7, scikit-learn 1.10, joblib · Streamlit 1.68, Plotly · httpx (optional) → Ollama / llama.cpp with Qwen3 4B (optional, unverified) · pytest, Hypothesis, ruff · GitHub Actions · PowerShell/BAT setup on Windows. Data: CREMA-D, RAVDESS, MELD, LibriSpeech. Full table with versions: Part 3.

## 8. Complete execution pipeline (one tick)

1. Hop of 16,000 samples ready in the ring (or file).
2. Half-duplex gate replaces assistant speech + 0.3 s with comfort noise.
3. Silero VAD with hysteresis → speech mask, onsets, latency.
4. openSMILE LLDs for the hop → 5 s window statistics; speech rate; pauses; quality and reliability.
5. Baseline z-scores; freeze / commit / rollback.
6. `Observation`.
7. EMOTE: enough speech? → wav2vec2 on 3 s + feature vector → heads → calibration → prior shift → smoothing → confidence → state or `uncertain` → `EmoteState`; distress feedback to the baseline.
8. Forecaster attaches 5/15/30 s probabilities (or nothing, if guarded off).
9. Controller: validate, update timers, rules 1 to 5, hysteresis, latch → `SafetyDecision`.
10. HAMILTON: features → scores for allowed actions → best → `enforce` → executed action; explanation on mode change.
11. Flat record → JSONL (flushed) → dashboard redraw within ~1 s.
12. Watchdog (live) re-evaluates every 0.25 s; staleness > 2.5 s → HANDOFF.

Failures: front end or EMOTE exceptions and invalid values → sticky HANDOFF; forecaster and LLM failures never change the mode. Full detail: Part 4.

## 9. All known issues (one line each; details in Part 8)

F1 calm openings mostly de-escalate · F2 17% held-out calm calls hand off · F3 baseline contamination 48% · A1 weak real-speech generalisation (MELD ~0.63 to 0.66) · A2 anger counted as distress · A3 forecaster worse than persistence · A4 small test sets · A5 weak detail head · E1 decision evaluation omits the forecaster's effect on HAMILTON · E2 stale benchmark reports quoted in README · E3 locked set not scored · B1 mic status errors unused · B2 sticky faults (by design) · B3 time drift after overrun · D1 httpx not pinned for Windows · D2 Full call view not run on laptop · D3 laptop checkout state unknown · D4 unused parselmouth · FE1 upload names not sanitised · S1 unauthenticated local UDP · S2 pickle trust · S3 no auth on Streamlit (localhost) · L1 non-commercial licences, no LICENSE · I1 to I6 incomplete items · R1 to R7 unmeasured risks (hall noise, p95 latency, echo, LLM latency, first-load time, monotone speakers, prior on phone audio).

## 10. Critical files and modules

| File | Why critical |
|---|---|
| `src/air/contracts.py` | every interface; masks; `enforce` |
| `src/air/safety/controller.py`, `config/safety.yaml` | all safety decisions |
| `src/air/pipeline/pipeline.py` | wiring and fault handling per tick |
| `src/air/pipeline/run.py` | live mic, watchdog, UDP, batch |
| `src/air/audio/frontend.py`, `baseline.py` | features and baseline |
| `src/air/emote/model.py` | `EmoteTracker` inference logic and constants |
| `src/air/emote/train.py`, `labels.py` | how the models are built and what labels mean |
| `src/air/hamilton/ranker.py`, `agent.py`, `config/hamilton.yaml` | action choice |
| `src/air/dashboard/live.py`, `live_proc.py`, `call_view.py` | the demo screen |
| `src/air/holdout.py`, `config/demo_holdout.yaml` | integrity of final results |
| `requirements-windows.txt`, `scripts/windows/setup.ps1` | laptop reproducibility |
| `models/emote/*.joblib`, `models/w2v2-msp-dim/model.onnx` (not in git) | the trained models |

## 11. Important technical decisions

Voice only, no ASR · deterministic safety controller as the only mode authority, never waiting on a model · LLM explains only, off the hot path · forecaster kept as an advisory, guarded fallback · 3 internal states + uncertain, richer 5-way detail kept for display · pretrained wav2vec2 kept and benchmarked; eGeMAPS kept; six indicators explicit · per-call adaptive baseline with contamination guards · acted/synthetic/stitched data for testing only, not real validation · speaker-independent splits and a locked final-test set · distress prior 0.25 · half-duplex with comfort noise · fail-safe handoff on faults, handoff latches · local-only deployment on a Windows laptop with pinned versions · honest repo for AI review. Dates and sources: Part 13 §14.5.

## 12. Immediate development priorities

1. Read the retrain result in "Apply component decisions to EMOTE"; ship only if net better; refresh `eval/` and README.
2. MBRR merges the PR stack in order (#4, #5, #3, #7, #6, #8, #9, #10, then this PR).
3. Update the laptop; `selftest`; run the Full call view at the laptop's resolution.
4. Team role-play recordings; recalibrate if needed.
5. MBRR decides on the scripted voice assistant.
6. Decision-quality table; score the locked set once; rehearse; freeze.

## 13. Long-term vision

A real-time, privacy-preserving vulnerability guard for automated collection calls: an AI agent that can only act inside limits set by an auditable deterministic controller, slows down or offers help when a borrower struggles, and transfers to a human when needed, calibrated on real consented calls and integrated with telephony and the lender's systems.

## 14. The most important things to understand as the developer

1. The controller, not any model, decides the mode; models only measure. Be able to walk through rules 1 to 5 and the latch.
2. Every accuracy number is on acted, read, TV or stitched speech. Real-call accuracy is unknown; MELD (~0.63 to 0.66) is the closest proxy.
3. The baseline makes z-scores personal, but it is not ready for the first ~10 s of voiced speech and is often contaminated; that is why calm openings are hard.
4. Confidence and abstention are part of safety: low confidence for 15 s hands off.
5. The forecaster is advisory because it is worse than persistence; it still nudges HAMILTON's choice inside the mask.
6. The LLM is optional decoration; the demo runs on templates.
7. The locked test set must be scored once and never tuned on.
8. The demo has three fallbacks: eGeMAPS backend, paced replay, finished-run view.

---

## Concise technical reference (for a developer or AI assistant continuing the work)

**Repo** `github.com/mbrr123/emo`. Package `air` in `src/air`. Top of stack `claude/project-thread-xjuhwu` (PR #10); handover branch `claude/project-thread-02dmv2`. Only PRs #1 and #2 are merged. Ask MBRR before merging.

**Run**: `pip install -e ".[dev,audio,emote,dashboard,hamilton]"` (+ CPU torch) · `python -m air.emote.fetch model` · bundles into `models/emote/` · `python -m air.dashboard` · `python -m air.pipeline <wav|folder|--mic>` · `pytest` · `ruff check .`

**Tick** = 1 s hop, 5 s window, 16 kHz. `Observation` → `EmoteState` → `SafetyDecision` → `HamiltonOutput` → record `air.pipeline/1` (JSONL flushed per line + Parquet).

**EMOTE constants** (`TrackerConfig`): abstain < 0.4 · min voiced 0.15 · first estimate 1.5 s speech · encoder window 3 s · EMA 0.5 · silence decay 0.97/s · distress prior 0.25 · baseline z only when ready.

**Safety constants** (`config/safety.yaml`): stale 2.5 s · grace 5 s · reliability < 0.3 for 10 s · distress ≥ 0.7 in 3 of 5 → HANDOFF · confidence < 0.4 for 15 s (baseline ready) → HANDOFF · distress ≥ 0.4 → DEESCALATE · exit < 0.3 for 10 s · latch on · forecast advisory · watchdog 0.25 s.

**Masks**: NORMAL all four · DEESCALATE slow_down / restructuring / handoff · HANDOFF handoff only. Strictness continue < restructuring < slow_down < handoff.

**HAMILTON**: score = bias + Σ w·{distress, forecast_rise, recency (τ 30 s), uncertainty (confident_at 0.6, only when baseline ready), trend, sustained (≥ 0.6)} + step bonus; ties → stricter; missing state → distress 1.0.

**Baseline** (`config/audio.yaml`): median/MAD×1.4826, floors, clip ±6, ready after 10 s voiced, max 60 ticks, commit delay 3, freeze on silence / bad audio / distress ≥ 0.5 / release 3 / atypical (≥ 2 gauges |z| ≥ 2.5; re-anchor after 20 if max distress < 0.3).

**Models**: wav2vec2 MSP-dim ONNX (Zenodo 6221127, ~610 MB, `AIR_W2V2_ONNX`) · `emote_w2v2.joblib` (w2v2+egemaps+bz+w2v2delta, phone-aug, 25% pretrained blend) · `emote_egemaps.joblib` (fallback) · forecaster params `config/forecast.yaml`. Pins: scikit-learn 1.10.0, lightgbm 4.7.0.

**Key measured numbers**: CREMA-D distress AUROC 0.915 · RAVDESS 0.724 · MELD 0.63 to 0.66 · phone 0.88 to 0.89 · 40 stitched calls: handoff before distress 0%, continue-while-distressed 0%, calm intro normal 33% · LibriSpeech calm calls handed off 0% fit / 17% check · contamination 48% · forecaster AUROC ~0.64 vs persistence ~0.71 · laptop tick p50 ~520 ms · tests 207 pass / 1 skip.

**Data rules**: CREMA-D split by actor (seed 0); locked: CREMA-D 1002, 1007, 1018, 1034, 1036, 1044, 1056, 1066; RAVDESS 19 to 24; MELD dev; LibriSpeech test-clean; 5 demo calls (seed 2026). `holdout.assert_clean` enforces.

**Do not**: add transcripts; let a model or LLM choose the mode; make the forecaster non-advisory without evidence it beats persistence; tune on the locked set; change safety thresholds without MBRR; merge without asking.

**Open questions for the team**: Was the generalisation retrain shipped, and with what numbers? What branch and bundles are on the laptop now? Will the scripted voice assistant be in the demo? Should anger stay inside "distress"? Will the LLM explainer be shown (needs Ollama + Qwen3 + httpx on the laptop)? Which licence for the repo?
