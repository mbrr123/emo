# AIR Assistance

Acoustically Intelligent and Responsible Assistant, team ThatGPT (Perfios x Techfest IIT Bombay, Agentic AI in BFSI, debt collections).

AIR reads a borrower's paralinguistic state from voice alone (no transcripts), forecasts distress 5, 15 and 30 seconds ahead, and stops automated collection pressure when the borrower is, or is about to be, in distress.

## Pipeline

```
audio (file or mic, 16 kHz mono)
  -> air.audio     VAD, eGeMAPS over a 5 s window every 1 s, speech rate, quality flags, personal baseline
  -> Observation
  -> air.emote     arousal / valence, 4 states, calibrated distress probability, confidence
  -> air.forecast  fallback particle filter -> P(distress) at 5/15/30 s (advisory; never changes detection or the mode)
  -> EmoteState
  -> air.safety    deterministic state machine -> mode + allowed-action mask (never waits on the LLM)
  -> air.hamilton  deterministic ranker inside the mask; Qwen3 writes explanations asynchronously
  -> enforce()     executed action = HAMILTON's choice if allowed, else the strictest allowed action
```

All cross-module data uses the pydantic models in [`src/air/contracts.py`](src/air/contracts.py). Build against `air.fakes` until the real upstream module exists.

## Layout

```
src/air/contracts.py   shared data contract (Observation, EmoteState, Forecast, Action, Mode, ActionMask, SafetyDecision)
src/air/fakes.py       fake streams for parallel development
src/air/audio/         audio front end
src/air/emote/         EMOTE models
src/air/forecast/      particle filter and baselines
src/air/safety/        safety controller
src/air/hamilton/      ranker and explanation client
src/air/dashboard/     Streamlit app (reads worker output only)
config/                thresholds and weights (YAML)
eval/                  one script per reported number
tests/                 pytest + Hypothesis
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core + tests
pip install -e ".[dev,audio]"      # add the audio front end, etc.
pytest
```

## Audio front end (`air.audio`)

```bash
pip install -e ".[dev,audio]"
python -m air.audio call.wav --realtime        # replay a recording at real time
python -m air.audio --mic                      # live microphone
python -m air.audio call.wav --jsonl obs.jsonl # dump every Observation
```

- File and mic both write 16 kHz mono into one ring buffer; the front end reads one 1 s hop at a time.
- Silero VAD on 32 ms chunks with hysteresis, 100 ms minimum speech and 300 ms hangover. Gives `is_speech`, `silence_run_s` and, after `FrontEnd.mark_agent_turn_end()`, `response_latency_s`.
- openSMILE eGeMAPSv02 LLDs run incrementally per hop (0.5 s left context); mean/std/p20/p50/p80 over the 5 s window, speech frames only (voiced frames for F0, jitter, shimmer, HNR, formants).
- Speech rate: syllable nuclei (de Jong & Wempe 2009) per second of speech, no transcript.
- Quality: SNR, clipping, noise floor, F0 confidence, digital-silence dropout -> `audio_reliability` (a pause is not bad audio; a dead stream is 0).
- Baseline: rolling median/MAD of accepted ticks. Frozen during silence, bad audio, atypical speech (2+ gauges beyond 2.5 SD) and while `FrontEnd.set_distress_feedback(p)` is at or above 0.5. `baseline_ready` after 10 s of accepted speech. Every window feature also gets a `__bz` baseline z-score.
- All thresholds in `config/audio.yaml`. Per-tick timing in `FrontEnd.last_stage_ms` / `latency_summary()`.

## EMOTE (`air.emote`)

```bash
pip install -e ".[dev,audio,emote]"
python -m air.emote.fetch model crema ravdess                  # ~1.4 GB, nothing committed
python -m air.emote.extract --crema data/raw/crema-d --ravdess data/raw/ravdess   # ~1 h on 4 cores
python -m air.emote.train                                      # ~1 min -> models/emote/*.joblib, eval/emote_report.json
python -m air.emote.eval_stream --calls 20                     # stitched calls through the live path + latency
python -m air.emote.report                                     # eval/emote_report.md
python -m air.emote.worker call.wav                            # one EmoteState line per second
```

In code: `EmoteTracker.load()` once, then `tracker.update(obs, frontend.window_audio())` every tick, and `frontend.set_distress_feedback(tracker.baseline_feedback(state))`. `air.emote.worker.emote_stream` does exactly that.

- **Primary backend.** audEERING `wav2vec2-large-robust-12-ft-emotion-msp-dim` (official ONNX export, run with onnxruntime) on the trailing 3 s of audio gives arousal, dominance, valence and a 1024-d embedding. LightGBM heads take [wav2vec2 A/D/V + 64 PCA components of the embedding + the same two minus the caller's own running median + 127 eGeMAPS window statistics + their baseline z-scores].
- **Fallback.** The same heads on eGeMAPS + baseline z only. Picked at start-up if the model file or onnxruntime is missing, and per tick if no audio is passed.
- **Outputs.** arousal / valence are the pretrained model's own values rescaled to −1..1. Three trained states (calm, agitated, subdued_distress), temperature-calibrated; `uncertain` is the abstention when confidence < 0.4. Distress probability is a separate binary head, isotonic-calibrated on held-out speakers. Confidence = isotonic P(state correct | top probability) × speech amount × audio reliability × (0.85 until the baseline is ready). During silence the last estimate is held and confidence decays 3 % per second. `evidence` is the three largest gauge z-scores.
- **Labels** (CREMA-D, `air/emote/labels.py`): anger and high-intensity fear/disgust → agitated; sadness and low-intensity fear → subdued_distress; neutral and happy → calm; low-intensity disgust left out. Distress = agitated or subdued_distress. Clips are weighted by voice-only rater agreement. Everything is split by actor; RAVDESS is test-only.
- **Training/serving match.** Training features come from running each clip through the real `FrontEnd`. Offline, baseline z-scores use the actor's other neutral clips in place of a call's first calm seconds, with the live formula; 15 % of training rows have them blanked so the heads also work before `baseline_ready`.
- **Results** are in [`eval/emote_report.md`](eval/emote_report.md).
- **Thresholds** are in `TrackerConfig` (`air/emote/model.py`).

## HAMILTON

`air.hamilton.Hamilton.step(decision, emote_state, script_step)` scores only the actions in the controller's mask with a linear model over current distress, forecast rise (P(distress in 15 s) minus current distress), recency of the last de-escalation and the script step. Weights are in `config/hamilton.yaml`; ties go to the stricter action; the executed action always comes from `enforce()`. On a mode change it returns a template explanation at once and asks the local Qwen3 (Ollama or llama.cpp, `/no_think`, JSON schema, 3 s timeout) for a two-sentence explanation and an empathetic line in the background. The LLM only describes the action and never chooses it. Check the local model with `python -m air.hamilton` (`pip install -e ".[hamilton]"`, then `ollama pull qwen3:4b`).

## Ground rules

- No transcripts, ASR or words anywhere. `tests/test_no_transcripts.py` enforces it.
- `air.safety` imports nothing from `air.hamilton` or any LLM client.
- Thresholds live in `config/`, not in code.
- No raw audio is written to disk; logs hold features and decisions only.

## Emotion states

calm, agitated (stressed/angry), subdued_distress (quiet distress/resigned), uncertain. Evasive and cooperative depend on what is said, so acoustic features cannot support them.

## Licences of components

opensmile and the audEERING wav2vec2 MSP-dim model are research/non-commercial only. Fine for the hackathon; replace before any production use.

## Forecaster (`air.forecast`), a fallback

The Monte Carlo forecast is advisory. EMOTE's detection and the safety controller are the protection;
the forecast is shown and logged but, under the default `forecast_policy: advisory` in
`config/safety.yaml`, no controller rule reads it. `GuardedForecaster` only ever sets
`EmoteState.forecast`, never raises, and switches itself off for the call after 3 failures or slow
steps. A malformed forecast is ignored rather than treated as a fault.

```bash
python -m air.forecast.collect --split calib --out data/interim/forecast/calib.parquet  # real EMOTE ticks
python -m air.forecast.collect --split test  --out data/interim/forecast/test.parquet
python -m air.forecast.fit data/interim/forecast/calib.parquet                          # -> config/forecast.yaml
python -m air.forecast.compare                                                          # -> eval/forecast_report.md
```

In code: `g = GuardedForecaster(ParticleForecaster(load_params()))`, `g.reset()` per call, then
`state = g.attach(state)` after EMOTE each tick.

What is real and what is assumed: the observation model (how EMOTE's output looks in each state, the
per-caller offset, tick-to-tick autocorrelation) is fitted on real EMOTE output from CREMA-D
calibration actors. The transition rates between states are a stated prior: no reachable dataset
records how a borrower's state changes second by second in a call. `config/forecast.yaml` records
the source of each.
