# AIR Assistance

[![CI](https://github.com/mbrr123/emo/actions/workflows/ci.yml/badge.svg)](https://github.com/mbrr123/emo/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-informational)

**Acoustically Intelligent and Responsible assistant** for debt-collection calls. Team ThatGPT, Perfios x Techfest IIT Bombay (Agentic AI in BFSI).

An automated collections agent keeps pushing for payment whether the borrower on the line is calm, angry or breaking down. AIR listens to *how* the borrower speaks, never to *what* they say: it estimates their emotional state from the voice alone every second, and a deterministic safety gate stops collection pressure, slows the agent down or hands the call to a human as soon as the borrower is, or is about to be, in distress.

**For the judges:** [technical report](docs/submission/AIR_technical_report.pdf) (6 pages) · [results summary table](docs/submission/AIR_results_summary.pdf) · [ethics and fairness note](docs/submission/AIR_ethics_fairness_note.pdf) · [slides](docs/submission/AIR_presentation.pdf) · [full results with reproduction commands](eval/RESULTS.md)

![Full call view: EMOTE state, advisory forecast, safety gate and HAMILTON's action over a call](docs/images/full_call_view.png)

*Full call view, replaying a stitched test call built from acted clips (not a real borrower). Top: EMOTE's state, the advisory distress forecast, the safety gate's mode and allowed actions, and HAMILTON's action with its explanation. Bottom: the whole call, with EMOTE state, gate mode and executed action as lanes.*

## What it does

| Agent | Job | How |
|---|---|---|
| **EMOTE** | Reads the caller's state from voice only, once a second | Pretrained wav2vec2 emotion model plus eGeMAPS acoustic features, compared against the caller's own baseline; LightGBM heads give a calibrated distress probability, a public state (calm, agitated, subdued distress, uncertain) and a confidence |
| **Forecaster** | P(distress) 5, 15 and 30 s ahead | Sequential Monte Carlo (particle) filter; advisory only, behind an isolation guard |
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
    E -- EmoteState --> P["air.forecast<br/>particle filter<br/>(advisory, guarded)"]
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

Windows demo laptop: double-click `setup_windows.bat`, then `run_demo.bat` ([docs/live_demo.md](docs/live_demo.md)). Collector voice agent that talks to you while you play the borrower: [docs/voice_agent.md](docs/voice_agent.md).

![EMOTE live screen: state tile, distress gauge, arousal/valence, the six acoustic indicators against the caller's baseline](docs/images/emote_live_screen.png)

*EMOTE detail view, replaying a stitched acted call: public state, distress, arousal/valence trail, the five internal estimates and the six acoustic indicators as z-scores against the speaker's own baseline.*

## Results

The frozen demo release **AIR1Release1** (commit `a85d3e1`), scored **once** on a locked, speaker-independent holdout reserved on 12 Dec 2026 and never used for training, calibration or tuning. Brackets are 95% intervals from resampling whole speakers. Full tables (per corpus, per class, per group) and every command: [eval/RESULTS.md](eval/RESULTS.md).

| Success metric | AIR | Test set | Baseline |
|---|---|---|---|
| Distress recall at 10% / 5% false alarms | **0.603 / 0.523** | CREMA-D locked, 8 actors, 654 clips | voice-change heuristic 0.197 / 0.136 |
| Distress AUROC | **0.884** (0.84–0.93) | same | heuristic 0.674; eGeMAPS-only 0.828 |
| UAR, 3 live states / 5 detailed states | **0.747** / 0.531 | same | chance 0.333 / 0.200 |
| CCC arousal / valence (mean over CREMA-D, RAVDESS, MELD) | 0.501 / 0.234 | locked sets | constant 0 |
| Content invariance: distress AUROC, audio vs text-only on the same clips | **0.884 vs 0.528** | CREMA-D locked, 12 identical sentences | text-only model |
| Fairness: largest distress-AUROC gap | sex 0.002, age band 0.027, race 0.030 (all CIs include 0) | CREMA-D, 26 unseen actors | parity 0 |
| Telephone channel (8 kHz, 300–3400 Hz, G.711 µ-law) | 0.865 | CREMA-D locked | clean 0.884 |
| Calm calls handed off (whole calls, full live stack) | **0 of 40** | LibriSpeech test-clean, 40 × 90 s | without calm-prior correction 2.5% |
| Latency per one-second update, p95 | **191 ms** EMOTE, 231 ms whole tick; 286 ms live mic with Qwen3 agents on | 4-core CPU; rehearsal laptop | target 500 ms |
| Ethics: no escalation after distress | proven by 4 Hypothesis property tests | [`tests/test_ethics_no_escalation.py`](tests/test_ethics_no_escalation.py) | |

Reproduce (about 1 h on 4 CPU cores):

```bash
pip install -e ".[audio,emote,dev]"
python -m air.emote.fetch model crema ravdess          # encoder + corpora (MELD dev and LibriSpeech test-clean: see eval/RESULTS.md)
python -m air.evaluation.judging extract               # locked-holdout features, clean + telephone
python -m air.evaluation.judging score                 # clip-level metrics
python -m air.evaluation.judging calls                 # full live stack on whole calls
python -m air.evaluation.judging render                # eval/RESULTS.md
python -m air.evaluation.team_recordings <folder>      # Indian English + Indian language set, Krippendorff's alpha
pytest tests/test_ethics_no_escalation.py tests/test_safety_properties.py
```

### Evaluation protocol

- **Speaker-independent splits everywhere.** CREMA-D is split by actor; RAVDESS 19–24, MELD dev and LibriSpeech test-clean are never trained on.
- **A locked final-test set.** [`config/demo_holdout.yaml`](config/demo_holdout.yaml) reserves 8 CREMA-D actors, RAVDESS actors 19–24, MELD dev, LibriSpeech test-clean and 5 stitched demo calls built only from the locked actors. [`src/air/holdout.py`](src/air/holdout.py) drops these speakers from every fitting script and raises if one slips in; [`tests/test_holdout.py`](tests/test_holdout.py) checks it. The release was scored on it once, on 14 Dec 2026.
- **Training/serving match.** Training features come from running every clip through the same live `FrontEnd` the demo uses.
- **Matched-text demo call.** [`docs/submission/matched_text_call.wav`](docs/submission/matched_text_call.wav): a locked CREMA-D actor says the same 12 sentences calmly, then angrily and sadly. Replay it in the dashboard ("Replay a recording") to watch the state change while the words stay identical.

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
src/air/forecast/      particle filter, baselines, isolation guard, fitting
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

## Next steps

1. Pilot on consented, real collection calls with a lender partner, with per-deployment calibration (one setting, `distress_prior`, fitted from about 20 labelled calls).
2. Commitment-credibility score: hesitation, pause and pitch-stability features at a promise-to-pay, against the caller's own baseline, compared with a transcript-only model on PTP outcomes.
3. More Indian languages, rated arousal/valence corpora and adversarial de-biasing of the encoder.
4. Agent-side conduct monitoring with the same pipeline on the agent channel.

## Team

Team ThatGPT: _[member names]_. Built for the Perfios x Techfest IIT Bombay hackathon, 2026. Third-party model and corpus licences are listed in [docs/design.md](docs/design.md#privacy-and-licences).
