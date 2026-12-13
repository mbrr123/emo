# Part 11. Configuration and execution

All commands are run from the repository root. Linux/macOS use `python`; on the Windows laptop use `.venv\Scripts\python`.

## 12.1 Requirements

| Item | Requirement |
|---|---|
| Python | ≥ 3.10 (`pyproject.toml`); CI uses 3.11 and 3.12; the laptop uses 3.12.10 64-bit |
| OS | Linux (cloud, CI) and Windows 10/11 x64 (laptop). macOS untested |
| CPU | any x86-64; measured on i5-1145G7 (live tick p50 ~520 ms) |
| RAM | not measured; the ONNX encoder alone is ~610 MB on disk |
| Disk | ~3 GB for the venv with CPU torch + model (estimate, not measured) |
| Mic | any; check levels with `miccheck` |

## 12.2 Install (developer machine)

```bash
git clone https://github.com/mbrr123/emo.git && cd emo
git checkout claude/project-thread-xjuhwu      # top of the open PR stack (until merged)
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU torch for Silero
pip install -e ".[dev,audio,emote,dashboard,hamilton]"
python -m air.emote.fetch model                 # wav2vec2 ONNX into models/w2v2-msp-dim/
# copy emote_w2v2.joblib and emote_egemaps.joblib into models/emote/
#   (from project files models/emote/, or train them, 12.5)
python -m air.dashboard.selftest                # loads everything, times the encoder
pytest                                          # add -o addopts="" for the summary line
ruff check .
```

Extras: `audio` (openSMILE, soundfile, sounddevice, parselmouth, silero-vad, scipy), `emote` (lightgbm, scikit-learn, onnxruntime, pandas, pyarrow, joblib), `dashboard` (streamlit, plotly), `hamilton` (httpx), `dev` (pytest, hypothesis, ruff).

**Version pinning matters for bundles.** Bundles are pickles; scikit-learn and lightgbm must match the training environment (1.10.0 and 4.7.0). `selftest` fails loudly on a mismatch.

## 12.3 Install (Windows laptop, one click)

1. `git clone https://github.com/mbrr123/emo.git` and check out the branch to demo (docs say `claude/project-thread-8zqygy`; for the full call view use PR #9's `claude/project-thread-7wqdke` or later).
2. Put the two bundles in `%USERPROFILE%\Downloads` (or pass `-Bundles <dir>`).
3. Double-click `setup_windows.bat` (runs `scripts\windows\setup.ps1`): finds or installs Python 3.12, creates `.venv`, installs `requirements-windows.txt`, fetches the encoder, copies bundles, runs `selftest`. Took ~27 min on the laptop.
4. Double-click `miccheck.bat`, talk 5 s; peaks should be between −25 and −3 dBFS.
5. Double-click `run_demo.bat` (= `python -m air.dashboard`).

Manual equivalent: `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\setup.ps1 -Bundles C:\path\to\bundles`.

## 12.4 Run

```bash
# Dashboard (demo)
python -m air.dashboard                    # http://localhost:8501
python -m air.dashboard --port 8502 --no-browser

# Headless pipeline
python -m air.pipeline call.wav                        # fast replay -> runs/call.jsonl + .parquet
python -m air.pipeline call.wav --speed 1              # paced, wall clock
python -m air.pipeline folder/ --out runs/x            # batch + all_ticks.parquet + summary.csv
python -m air.pipeline --mic --device 1 --control-port 7788 --seconds 120
python -m air.pipeline call.wav --egemaps-only --no-forecast --llm --no-half-duplex
python -m air.pipeline call.wav --turns call.turns.csv --labels call.labels.csv --holdoff 0.3 --quiet

# Control a running mic call (assistant speech on/off, stop)
python -c "import socket;socket.socket(socket.AF_INET,socket.SOCK_DGRAM).sendto(b'stop',('127.0.0.1',7788))"

# Component-level
python -m air.audio call.wav --jsonl obs.jsonl         # front end only
python -m air.emote.worker                             # front end + EMOTE (see its --help)
python -m air.hamilton                                 # LLM smoke test (needs Ollama/llama.cpp + httpx)

# Tools
python -m air.dashboard.miccheck --list
python -m air.dashboard.miccheck --record 120 demo_audio/my_voice.wav
python -m air.pipeline.democall                        # stitched tuning calls
```

## 12.5 Rebuild models and reports

```bash
python -m air.emote.fetch model crema ravdess
python -m air.emote.extract --crema data/raw/crema-d --ravdess data/raw/ravdess --what both
python -m air.emote.train                      # add --augment <phone-band interim dir> for the shipped variant
python -m air.emote.report
python -m air.emote.benchmark --channel telephone
python -m air.emote.benchmark --channel clean --meld data/raw/meld
python -m air.forecast.collect --split calib --out data/interim/forecast/calib.parquet
python -m air.forecast.collect --split test  --out data/interim/forecast/test.parquet
python -m air.forecast.fit data/interim/forecast/calib.parquet     # rewrites config/forecast.yaml
python -m air.forecast.compare
python -m air.evaluation.decisions --ticks data/interim/forecast/test.parquet
python -m air.evaluation.calm_calls --root data/raw/librispeech/LibriSpeech/dev-clean --priors 0.5 0.35 0.25
python -m air.evaluation.demo_calls            # locked calls; never tune on them
```

The exact augmentation directory used for the shipped model is recorded in the "Apply component decisions to EMOTE" thread, not in the repo. Training is deterministic up to LightGBM threading.

## 12.6 Configuration knobs most likely to be touched

| Knob | File | Default | Effect |
|---|---|---|---|
| `distress_prior` | `TrackerConfig` in `emote/model.py` (code, not YAML) | 0.25 | lower → fewer calm false alarms, later detection |
| `first_estimate_min_speech_s` | same | 1.5 | |
| `abstain_below` | same | 0.4 | |
| handoff distress threshold, k of n | `config/safety.yaml` | 0.7, 3 of 5 | safety-critical: ask MBRR |
| de-escalate threshold | `config/safety.yaml` | 0.4 | safety-critical |
| exit dwell | `config/safety.yaml` | 10 s | |
| `latch_handoff` | `config/safety.yaml` | true | |
| `forecast_policy` | `config/safety.yaml` | advisory | `deescalate_only` lets p15 ≥ 0.5 de-escalate |
| ranker weights | `config/hamilton.yaml` | see file | `forecast_rise` weights control the forecaster's influence on actions |
| LLM backend/model | `config/hamilton.yaml` | ollama, qwen3:4b | only used with `--llm` |
| baseline ready seconds, freeze thresholds | `config/audio.yaml` | 10 s, 0.5 | contamination trade-off |
| VAD thresholds | `config/audio.yaml` | on 0.5 / off 0.35 | |
| `AIR_W2V2_ONNX` | env | `models/w2v2-msp-dim/model.onnx` | encoder location |

Unknown keys in `safety.yaml` and `hamilton.yaml` are rejected, and `safety.yaml` is checked for consistency (e.g. exit thresholds below entry thresholds); a test asserts the YAML matches the code defaults.

## 12.7 Demo-day runbook (from `docs/live_demo.md`, abridged)

1. Plug in the laptop; disable Windows audio enhancements; allow desktop apps to use the mic.
2. Pull the demo branch; `selftest`; `miccheck`.
3. Record a backup clip; keep a finished run JSONL for "Open a finished run".
4. Start the dashboard 2 minutes early so the models are loaded; do one throw-away run.
5. If the live mic misbehaves: switch to "Replay a recording"; if the laptop struggles: "Open a finished run" (no models).
