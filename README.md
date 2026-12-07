# AIR Assistance

Acoustically Intelligent and Responsible Assistant, team ThatGPT (Perfios x Techfest IIT Bombay, Agentic AI in BFSI, debt collections).

AIR reads a borrower's paralinguistic state from voice alone (no transcripts), forecasts distress 5, 15 and 30 seconds ahead, and stops automated collection pressure when the borrower is, or is about to be, in distress.

## Pipeline

```
audio (file or mic, 16 kHz mono)
  -> air.audio     VAD, eGeMAPS over a 5 s window every 1 s, speech rate, quality flags, personal baseline
  -> Observation
  -> air.emote     arousal / valence, 4 states, calibrated distress probability, confidence
  -> air.forecast  regime-switching particle filter -> P(distress) at 5/15/30 s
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

## Ground rules

- No transcripts, ASR or words anywhere. `tests/test_no_transcripts.py` enforces it.
- `air.safety` imports nothing from `air.hamilton` or any LLM client.
- Thresholds live in `config/`, not in code.
- No raw audio is written to disk; logs hold features and decisions only.

## Emotion states

calm, agitated (stressed/angry), subdued_distress (quiet distress/resigned), uncertain. Evasive and cooperative depend on what is said, so acoustic features cannot support them.

## Licences of components

opensmile and the audEERING wav2vec2 MSP-dim model are research/non-commercial only. Fine for the hackathon; replace before any production use.
