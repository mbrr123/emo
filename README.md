# AIR Assistance

[![CI](https://github.com/mbrr123/emo/actions/workflows/ci.yml/badge.svg)](https://github.com/mbrr123/emo/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-informational)

**Acoustically Intelligent and Responsible assistant** for debt-collection calls. Team ThatGPT, Perfios x Techfest IIT Bombay (Agentic AI in BFSI).

An automated collections agent keeps pushing for payment whether the borrower on the line is calm, angry or breaking down. AIR listens to *how* the borrower speaks, never to *what* they say: it estimates their emotional state from the voice alone every second, and a deterministic safety gate stops collection pressure, slows the agent down or hands the call to a human as soon as the borrower is, or is about to be, in distress.

![Full call view: EMOTE state, advisory forecast, safety gate and HAMILTON's action over a call](docs/images/full_call_view.png)

*Full call view, replaying a stitched test call built from acted clips (not a real borrower). Top: EMOTE's state, the advisory distress forecast, the safety gate's mode and allowed actions, and HAMILTON's action with its explanation. Bottom: the whole call, with EMOTE state, gate mode and executed action as lanes.*

## What it does

| Agent | Job | How |
|---|---|---|
| **EMOTE** | Reads the caller's state from voice only, once a second | Pretrained wav2vec2 emotion model plus eGeMAPS acoustic features, compared against the caller's own baseline; LightGBM heads give a calibrated distress probability, a public state (calm, agitated, subdued distress, uncertain) and a confidence |
| **Forecaster** | P(distress) 5, 15 and 30 s ahead, and how fast *this* caller escalates | Adaptive Sequential Monte Carlo: a particle filter over each caller's escalation and recovery rates, learned during the call, with an exact HMM forward filter as cross-check; advisory only, behind an isolation guard |
| **Safety controller** | Decides what the agent is *allowed* to do | Small deterministic state machine with a watchdog; fails safe to human handoff; never waits on an ML model or an LLM |
| **HAMILTON** | Picks the next action inside that mask | Deterministic linear ranker over distress, trend, forecast and confidence acts every second. On top, a **tool-using Qwen3 agent** (local) reacts to state, mode and script changes: it calls tools (EMOTE history, forecast, actions tried, a MOCK borrower account and MOCK restructuring policy) and proposes an action, a script line and a concrete restructuring plan. Deterministic validation and the safety mask decide whether the proposal is used |
| **Briefing agent** | Briefs the human agent on handoff | Qwen3 writes three lines (emotional trajectory, what was tried, what to offer); a deterministic brief is shown at once and stays if the LLM fails |

Actions: *Continue*, *Slow down and empathise*, *Offer restructuring*, *Human handoff*.

## Architecture

```mermaid
flowchart LR
    A["Audio<br/>mic or file, 16 kHz"] --> G["Half-duplex gate<br/>mutes the assistant's own voice"]
    G --> F["air.audio<br/>VAD, eGeMAPS, speech rate,<br/>quality, personal baseline"]
    F -- Observation --> E["air.emote<br/>wav2vec2 + eGeMAPS heads<br/>distress, state, confidence"]
    E -- distress feedback<br/>freezes the baseline --> F
    E -- EmoteState --> P["air.forecast<br/>adaptive particle filter<br/>+ HMM cross-check<br/>(advisory, guarded)"]
    P -- EmoteState + forecast --> S["air.safety<br/>deterministic controller<br/>mode + allowed actions"]
    S -- SafetyDecision --> H["air.hamilton<br/>ranker inside the mask"]
    H -- proposed --> X{"enforce()"}
    S -- mask --> X
    X -- executed action --> O["Assistant / human agent<br/>+ dashboard"]
    H -. "trigger on change" .-> L["Qwen3 HAMILTON agent<br/>tool calls, background thread"]
    L -. "proposal" .-> V{"validate_proposal()<br/>never less careful<br/>than the ranker"}
    V -.-> X
    S -. "handoff" .-> BR["Qwen3 briefing agent<br/>3-line brief for the human"]
```

Every 1 s hop runs left to right in one thread; a separate watchdog thread re-evaluates the controller every 250 ms, so a stalled or crashed pipeline still hands off within 3 s. All cross-module data uses the pydantic models in [`src/air/contracts.py`](src/air/contracts.py), and `enforce()` there is the only path from HAMILTON to the speaking assistant.

## Quickstart

```bash
pip install -e ".[dev,audio,emote,dashboard,hamilton]"   # Python 3.11 or 3.12, CPU only
pytest                                          # ~200 tests, no models or data needed
python -m air.dashboard                         # live screen at http://localhost:8501
ollama pull qwen3:1.7b                          # optional: the local LLM for HAMILTON's agents
python -m air.hamilton.agentbench               # agent + brief latency on this machine
```

The tests run on synthetic audio and stub models, so they need nothing beyond the install. The dashboard and `python -m air.pipeline call.wav` need the trained EMOTE bundles in `models/emote/` (not in git, because of the corpora's licences). To rebuild them from the public corpora:

```bash
python -m air.emote.fetch model crema ravdess   # wav2vec2 ONNX + CREMA-D + RAVDESS, ~1.4 GB
python -m air.emote.extract --crema data/raw/crema-d --ravdess data/raw/ravdess   # ~1 h on 4 cores
python -m air.emote.train                       # ~1 min -> models/emote/*.joblib + eval/emote_report.json
```

Windows demo laptop: double-click `setup_windows.bat`, then `run_demo.bat` ([docs/live_demo.md](docs/live_demo.md)).

![EMOTE live screen: state tile, distress gauge, arousal/valence, the six acoustic indicators against the caller's baseline](docs/images/emote_live_screen.png)

*EMOTE detail view, replaying a stitched acted call: public state, distress, arousal/valence trail, the five internal estimates and the six acoustic indicators as z-scores against the speaker's own baseline.*

## Results

Every number links to the report that holds it; each report names the script that produced it and states its data provenance at the top. **All of these are on acted, read or stitched speech, not on real collection calls** (see [Limitations](#limitations)).

| What is measured | Result | Data | Report (script) |
|---|---|---|---|
| Distress detection, AUROC | **0.915** (95% CI 0.89–0.93) | CREMA-D, 18 actors never trained on | [emote_report.md](eval/emote_report.md) (`air.emote.train`) |
| Quiet distress (sad, low-intensity fear), AUROC | **0.935** (0.91–0.95) | same | same |
| Cross-corpus distress AUROC | 0.724 (0.67–0.78) | RAVDESS, never trained on | same |
| Real (non-acted) TV dialogue, distress AUROC | 0.631 | MELD | [emote_benchmark_clean.md](eval/emote_benchmark_clean.md) (`air.emote.benchmark --channel clean`) |
| Phone channel (8 kHz, 300–3400 Hz, mu-law) | AUROC 0.931 → 0.881 | CREMA-D test; model before phone-band augmentation | [emote_benchmark_telephone.md](eval/emote_benchmark_telephone.md) (`air.emote.benchmark --channel telephone`) |
| Calibration of distress probability, ECE | 0.032 | CREMA-D test | [emote_report.md](eval/emote_report.md) |
| Agent kept pushing while caller was distressed | **0.0%** of distressed ticks | 40 stitched calls, CREMA-D test actors | [decision_report.md](eval/decision_report.md) (`air.evaluation.decisions`) |
| Calls handed off before any distress | **0%** (was 60% before the 12 Dec fixes) | same | same |
| Calm opening kept in normal mode | 33.2% (24.3–44.5%) of calm-opening ticks | same | same |
| Neutral read speech: share of ticks in normal mode | 61.9%; 17% of calls handed off | LibriSpeech, held-out half of speakers | [calm_calls_report.md](eval/calm_calls_report.md) (`air.evaluation.calm_calls`) |
| Forecaster changes a safety decision | 0 of 3,447 ticks (on, off, or crashing every tick) | 40 stitched calls | [forecast_report.md](eval/forecast_report.md) (`air.forecast.compare`) |
| Forecast: new distress episode in a calm caller within 15 s, AUROC | **0.607** (persistence 0.486, HMM 0.527); replicate 0.555 (persistence 0.525, HMM 0.564) | 45 stitched calls with slow / medium / fast callers from test actors; replicate: 45 from calibration actors | [forecast_benchmark.md](eval/forecast_benchmark.md) (`air.forecast.benchmark`) |
| Forecast: learned vs true caller escalation speed | Spearman rho **0.63**; replicate 0.56 (end of call) | same | same |
| Forecast: any distress within 15 s, AUROC | 0.615 (persistence 0.678) | 40 stitched calls, identical random dynamics | same |

Brackets are 95% intervals from resampling whole speakers. Detection, forecasting and decision quality are measured separately, and the decision report also replays each call with perfect ("oracle") perception, so the cost of imperfect perception is visible on its own.

### Evaluation protocol

- **Speaker-independent splits everywhere.** CREMA-D is split by actor (51 train, 14 calibration, 18 test); RAVDESS and MELD are never trained on. No clip-level leakage.
- **A locked final-test set.** On 12 Dec, after the 18 CREMA-D test actors had been used to tune decisions, we reserved a fresh set in [`config/demo_holdout.yaml`](config/demo_holdout.yaml): 8 CREMA-D actors removed from training, RAVDESS actors 19–24, MELD dev, LibriSpeech test-clean, and 5 stitched demo calls built only from the locked actors. [`src/air/holdout.py`](src/air/holdout.py) drops these speakers from every fitting script and raises if one slips in; [`tests/test_holdout.py`](tests/test_holdout.py) checks it. The set is scored once, at code freeze; it has **not** been scored yet, so no number above comes from it.
- **Training/serving match.** Training features come from running every clip through the same live `FrontEnd` the demo uses, so the heads see exactly what they see at serving time.

More detail: [docs/evaluation.md](docs/evaluation.md).

## Safety by construction

- **Fail-safe.** No EMOTE update for 2.5 s, an exception anywhere upstream, a NaN or out-of-range output, a call-id mismatch, or 10 s of unusable audio all mean *human handoff*. The controller itself never raises; an internal error is a handoff too.
- **The mask is enforced, not suggested.** HAMILTON ranks only inside the controller's mask, and `enforce()` replaces anything outside it (or `None`, or garbage) with the strictest allowed action. A Hypothesis property test checks this over random event streams.
- **The LLM proposes, deterministic code disposes.** Qwen3 runs locally in background threads and is never awaited on the tick. A proposal from the HAMILTON agent is used only if `validate_proposal()` accepts it on that tick (same safety mode, not stale, inside the mask, never less careful than the ranker except swapping "slow down" for a policy-checked restructuring offer, confident EMOTE reading) and `enforce()` lets it through. A timeout, a dead server or malformed output leaves the ranker and the templates in charge. `air.safety` imports nothing from `air.hamilton` or any LLM client, and a test enforces the import allowlist. Details: [docs/agents.md](docs/agents.md).
- **No words, ever.** No ASR, no transcripts, no text features; [`tests/test_no_transcripts.py`](tests/test_no_transcripts.py) fails the build if any appear. No raw audio is written to disk by the pipeline; logs hold features and decisions only.
- **Tested failure modes.** [`tests/test_safety_faults.py`](tests/test_safety_faults.py) kills the EMOTE thread, feeds stale, NaN and wrongly typed states, and checks the watchdog still hands off within 3 s; [`tests/test_failsafe_pipeline.py`](tests/test_failsafe_pipeline.py) breaks the front end, EMOTE, the ranker, the LLM and the forecaster in turn inside the full pipeline.

Why it is built this way: [docs/design.md](docs/design.md).

## Repository layout

```
src/air/contracts.py   shared data contract and enforce()
src/air/audio/         audio front end: VAD, eGeMAPS window, speech rate, quality, adaptive baseline
src/air/emote/         EMOTE: wav2vec2 encoder, LightGBM heads, training, benchmarks
src/air/forecast/      adaptive particle filter, HMM forward filter, baselines, isolation guard, fitting, benchmark
src/air/safety/        deterministic safety controller and watchdog loop
src/air/hamilton/      ranker, Qwen3 agents (agentic.py), tools + MOCK account (tools.py), LLM client
src/air/pipeline/      end-to-end runner: file, folder, live mic -> JSONL / Parquet per tick
src/air/dashboard/     Streamlit live screen and full call view
src/air/evaluation/    decision-quality, false-alarm and demo-call scripts
src/air/holdout.py     locked final-test set guard
config/                every threshold and weight (YAML), none in code
eval/                  generated reports (Markdown + JSON)
docs/                  design, evaluation, component reference, live demo guide
tests/                 pytest + Hypothesis
```

Component reference (front end, EMOTE, forecaster, HAMILTON, runner, dashboard): [docs/components.md](docs/components.md).

## Limitations

We would rather you read these here than find them yourself.

- **No real collection calls.** Every result is on acted speech (CREMA-D, RAVDESS), read speech (LibriSpeech), TV dialogue (MELD) or stitched calls made from acted clips. Accuracy on real borrowers over real phone lines is unmeasured. The drop from 0.915 on CREMA-D to 0.724 on RAVDESS and 0.631 on MELD shows the domain gap is real.
- **"Distress" is a proxy.** The label is acted anger, fear and sadness. Real financial distress may sound different, and anger is not the same as distress; the internal five-way estimate keeps them apart, but the safety rule does not yet.
- **Calm openings still trigger de-escalation.** Only about a third of calm-opening ticks stay in normal mode on the stitched calls, and 17% of neutral LibriSpeech calls were handed off. The error is in the safe direction (slowing down, not pushing), but it costs collection effectiveness.
- **Baseline contamination.** 48% of the ticks committed to a caller's baseline still contain distress audio in their 5 s window, because windows overlap and some distress is not detected. The guards did not move this number; lowering the freeze threshold is the next step.
- **The forecaster's dynamics are not validated on real calls.** It learns each caller's escalation speed (Spearman rho 0.63 and 0.56 in two sets of stitched slow / medium / fast callers), but turning that into better ranking is not robust yet: onset AUROC 0.61 vs 0.49 for persistence in one set, 0.555 vs 0.525 (HMM 0.564) in the replicate, and it loses to persistence where every caller has the same random dynamics (0.62 vs 0.68). We chose the dynamics of all these test sets. It is advisory: no safety rule reads it, and HAMILTON's ranker gives it zero weight because reading it changed 2-4% of actions with no protection gain. The population rates are a stated prior; no dataset records how a borrower's state changes second by second.
- **Stitched calls are not ground truth for dynamics.** We chose the block order, so they test the loop, not how real callers move between states.
- **The LLM agents are slow on a laptop CPU and their decisions are not evaluated.** A Qwen3 agent decision takes tens of seconds on a laptop CPU (qwen3:1.7b: ~15 s on 4 idle cloud cores, about twice that on the i5 laptop); the deterministic layer acts meanwhile. The decision-quality report scores the deterministic layer only. The borrower account and restructuring policy the agent reasons over are mock data.
- **Licences.** openSMILE and the audEERING wav2vec2 model are research / non-commercial only. Fine for a hackathon; replace before any production use.

## Next steps

1. Record and label team role-play calls on the demo set-up, recalibrate on them, and score the locked test set once.
2. Pilot on consented, real collection calls (with the lender's compliance team) to measure the domain gap directly.
3. Retrain with telephone-band augmentation and real phone-line noise; separate anger from distress in the safety rule.
4. Fix baseline contamination by freezing earlier, and set the forecaster's population rate prior from real calls (the per-caller adaptation then starts from a realistic centre).

## Team

Team ThatGPT. Built for the Perfios x Techfest IIT Bombay hackathon, 2026. Third-party model and corpus licences are listed in [docs/design.md](docs/design.md#privacy-and-licences).
