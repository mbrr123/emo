# Part 9. Codebase walkthrough

Package `air` under `src/air/` (installed as `air-assistance`, `pip install -e .`), about 8,800 lines of Python in 62 modules, plus 25 test modules. Line counts below are from the PR #10 branch.

## 10.1 Repository layout

```
emo/
├── src/air/                 the package
│   ├── contracts.py         pydantic data contracts shared by every component (354)
│   ├── fakes.py             fake Observation / EmoteState streams for tests (98)
│   ├── holdout.py           locked final-test speakers: drop / assert_clean (44)
│   ├── audio/               front end (PR #1, extended in #4, #6, #7)
│   ├── emote/               EMOTE models, training, evaluation (PR #4, #7)
│   ├── forecast/            particle filter and its evaluation (PR #5)
│   ├── safety/              deterministic controller + watchdog (PR #2)
│   ├── hamilton/            action ranker + explanations (PR #3, #4, #7)
│   ├── pipeline/            end-to-end runner (PR #6)
│   ├── dashboard/           Streamlit screens (PR #8, #9)
│   └── evaluation/          decision quality, calm calls, demo calls (PR #7)
├── config/                  YAML: audio, safety, hamilton, forecast, demo_holdout
├── tests/                   pytest + Hypothesis (25 modules, 208 tests)
├── eval/                    committed reports (*.md + *.json)
├── docs/                    design, evaluation, components, live_demo, images, handover (this)
├── scripts/windows/setup.ps1, setup_windows.bat, run_demo.bat, miccheck.bat
├── data/README.md           how to fetch corpora (data itself git-ignored)
├── requirements-windows.txt pinned laptop environment
├── pyproject.toml           package metadata, deps, ruff + pytest config
└── .github/workflows/ci.yml ruff + pytest on Python 3.11 and 3.12, CPU torch
```

Not in git: `data/raw`, `data/interim`, `models/` (bundles + ONNX), `runs/`, `demo_audio/`.

## 10.2 Entry points

| Command | Module | What it does |
|---|---|---|
| `python -m air.dashboard [--port 8501] [--no-browser]` | `dashboard/__main__.py` | starts Streamlit on localhost with `live.py` |
| `python -m air.dashboard.miccheck [--list] [--record N x.wav]` | `dashboard/miccheck.py` | lists devices, measures levels, records a test clip |
| `python -m air.dashboard.selftest` | `dashboard/selftest.py` | loads every model, checks scikit-learn version vs bundles, times the encoder |
| `python -m air.pipeline …` | `pipeline/__main__.py` | file / folder / mic runner (flags in Part 11) |
| `python -m air.pipeline.democall` | `pipeline/democall.py` | builds stitched test calls with a synthetic assistant voice |
| `python -m air.audio [file] [--mic] [--realtime] [--vad silero|energy] [--jsonl]` | `audio/__main__.py` | front end only, prints Observations |
| `python -m air.emote.worker` | `emote/worker.py` | front end + EMOTE only, per-tick lines and latency |
| `python -m air.emote.fetch model crema ravdess` | `emote/fetch.py` | downloads the ONNX model and corpora |
| `python -m air.emote.extract --crema … --ravdess …` | `emote/extract.py` | feature extraction for training |
| `python -m air.emote.train [--augment dir]` | `emote/train.py` | trains and ships the bundles, writes `eval/emote_report.json` |
| `python -m air.emote.report` | `emote/report.py` | renders `emote_report.md` |
| `python -m air.emote.benchmark --channel telephone|clean [--meld dir]` | `emote/benchmark.py` | channel / real-speech benchmarks |
| `python -m air.emote.eval_stream` | `emote/eval_stream.py` | streaming check on stitched test-actor calls |
| `python -m air.forecast.collect --split calib|test --out f.parquet` | `forecast/collect.py` | stitched calls → tick table |
| `python -m air.forecast.fit ticks.parquet` | `forecast/fit.py` | fits emissions → `config/forecast.yaml` |
| `python -m air.forecast.compare` | `forecast/compare.py` | forecaster vs baselines, decision invariance → `forecast_report` |
| `python -m air.evaluation.decisions --ticks …` | `evaluation/decisions.py` | decision-quality report |
| `python -m air.evaluation.calm_calls` | `evaluation/calm_calls.py` | LibriSpeech calm-call check per prior |
| `python -m air.evaluation.demo_calls` | `evaluation/demo_calls.py` | builds the 5 locked demo calls |
| `python -m air.hamilton` | `hamilton/__main__.py` | one-shot LLM smoke test |

## 10.3 Module by module

### `contracts.py`
Pydantic v2 models with `extra="forbid"` and range-checked fields: `QualityFlags`, `Observation`, `EmotionState`, `Regime`, `Forecast`, `Indicator`, `AcousticIndicators`, `DetailedState`, `EmoteDetail`, `EmoteState`, `Action`, `ACTION_STRICTNESS`, `Mode`, `MODE_STRICTNESS`, `ActionMask` (`strictest()`, `allows()`), `MODE_MASKS`, `Rule`, `SafetyDecision`, `enforce(mask, proposed)`. Change here = change everywhere; bump `SCHEMA_VERSION`.

### `audio/`
| File | Key items |
|---|---|
| `config.py` | `AudioConfig` dataclasses loaded from `config/audio.yaml` (`load_config`) |
| `ring.py` | `RingBuffer` (thread-safe, `wait_for`, `read`, `Overrun`, `close`) |
| `sources.py` | `MicSource` (sounddevice callback → ring, resampling), `FileSource`, `load_audio` |
| `vad.py` | `SileroVad`, `EnergyVad`, `make_vad`, `SpeechSegmenter` (hysteresis, onsets, latency) |
| `features.py` | `LldExtractor` (openSMILE with context), `aggregate` (window stats), LLD names |
| `speech_rate.py` | `speech_rate()` syllable-nuclei detector |
| `quality.py` | `assess()` → reliability and quality fields |
| `baseline.py` | `AdaptiveBaseline` (update, z, freeze reasons, commit delay, re-anchor) |
| `frontend.py` | `FrontEnd.process_hop`, `window_audio`, `set_distress_feedback`, `mark_agent_turn_end`, `last_stage_ms` |
| `runner.py` | `run_file`, `run_mic` (front end only) |
| `synth.py` | synthetic vowel-like audio for tests |

### `emote/`
| File | Key items |
|---|---|
| `encoder.py` | `W2v2Encoder` (onnxruntime session; path from `AIR_W2V2_ONNX` env var or default `models/w2v2-msp-dim/model.onnx`) |
| `features.py` | column lists; `offline_baseline_z` for training |
| `labels.py` | corpus parsers and label mapping, sample weights |
| `extract.py` | clip → FrontEnd + encoder → interim files |
| `train.py` | splits, holdout check, augmentation, five variants, calibration, shipping, report JSON |
| `model.py` | `Bundle` (matrix, predict), `TrackerConfig`, `EmoteTracker` (load, update, baseline_feedback) |
| `worker.py` | `emote_file` loop + CLI |
| `benchmark.py` | channel simulation (telephone: 8 kHz, 300 to 3400 Hz, mu-law) and MELD |
| `eval_stream.py`, `report.py`, `fetch.py` | streaming check, markdown report, downloads |

### `forecast/`
`filter.py` (`ParticleForecaster`, plus the `PersistenceForecaster` and `EwmaForecaster` baselines), `params.py` (`ForecastParams`, `Emission`; each parameter tagged `fitted` or `prior`, YAML I/O), `guard.py` (`Forecaster` protocol, `GuardedForecaster`), `collect.py`, `fit.py`, `compare.py`.

### `safety/`
`config.py` (`SafetyConfig` from `config/safety.yaml`, consistency checks), `controller.py` (`SafetyController.observe/tick/report_fault/reset`, `validate_state`), `loop.py` (`SafetyLoop` watchdog thread). Imports are allow-listed by a test: no numpy-heavy or model packages.

### `hamilton/`
`config.py` (`HamiltonConfig`, weights; unknown keys rejected), `ranker.py` (`Features`, `Ranking`, `extract_features`, `temporal_context`, `rank`), `agent.py` (`Hamilton.step`, `HamiltonOutput`, `scripted_step`, `DEFAULT_SCRIPT`), `explain.py` (`Explainer`, prompt, validation, templates), `llm.py` (`LLMBackend` protocol, `OllamaBackend`, `LlamaCppBackend`, `make_backend`).

### `pipeline/`
`pipeline.py` (`CallPipeline.create/step`, fault handling, forecaster wiring), `gate.py` (`HalfDuplexGate`), `run.py` (`iter_hops`, `iter_ring_hops`, `run_file`, `run_batch`, `LiveCall`, `run_mic`, UDP control), `records.py` (`build_record`, `watchdog_record`, `RecordSink`), `democall.py`.

### `dashboard/`
`live.py` (Streamlit page: sidebar inputs, Start/Stop, fragment refresh, views), `live_proc.py` (`LiveRun`, `RecordedRun`, `pipeline_cmd`, level report; must hold classes used across reruns), `call_view.py` (Full call panels, timeline, Plotly figures), `miccheck.py`, `selftest.py`.

### `evaluation/`
`decisions.py` (oracle vs EMOTE policies, v1 vs v2 ranker, contamination, speaker bootstrap), `calm_calls.py` (LibriSpeech stitched calm calls), `demo_calls.py` (locked calls).

## 10.4 Configuration files

| File | Controls | Read by |
|---|---|---|
| `config/audio.yaml` | sample rate, hop, window, VAD thresholds, LLD context, quality thresholds, baseline (ready seconds, max ticks, floors, freeze thresholds, commit delay, re-anchor) | `audio.config.load_config` |
| `config/safety.yaml` | thresholds, k-of-n, timers, hysteresis, latch, forecast policy, watchdog period | `safety.config` |
| `config/hamilton.yaml` | ranker weights, LLM settings, banned phrases, template lines | `hamilton.config` |
| `config/forecast.yaml` | particle count, rates (prior), emissions (fitted), AR/Gamma params | `forecast.params` |
| `config/demo_holdout.yaml` | locked speakers and splits | `air.holdout` |

## 10.5 Environment variables

| Variable | Effect |
|---|---|
| `AIR_W2V2_ONNX` | path to the encoder ONNX (default `models/w2v2-msp-dim/model.onnx`) |
| `HYPOTHESIS_PROFILE` | `default` (300 examples) or `thorough` (10,000) for property tests |
| `PYTHONUNBUFFERED`, `PYTHONIOENCODING` | set by the dashboard for its child process |

No other environment variables, no `.env` file, no secrets.

## 10.6 Tests

208 tests in 25 modules (2026-12-12 run on the PR #10 branch: 207 passed, 1 skipped because no trained models exist in CI; 68 s; `ruff check .` clean).

| Module | Covers |
|---|---|
| `test_contracts.py` | contract validation, masks, `enforce` |
| `test_audio_*` (5) | ring/sources, VAD, front end features, baseline, integration on synthetic audio |
| `test_emote.py` | labels, features, bundle on synthetic data; one test skipped without trained models |
| `test_forecast.py` | filter, guard, params |
| `test_safety_rules.py`, `_faults.py`, `_properties.py`, `_isolation.py` | rules, fault injection incl. a real thread killed, Hypothesis invariants, import allow-list |
| `test_hamilton_ranker.py`, `_explain.py`, `_isolation.py` | ranking, explanation validation and timeouts with fake backends |
| `test_pipeline.py` | gate, wiring, clocks, faults, records, paced replay |
| `test_failsafe_pipeline.py` | end-to-end fault injection (front end crash, bad EMOTE values, ranker crash, slow LLM, broken forecaster, random faults, dropout) |
| `test_dashboard_live.py`, `_call_view.py` | command building, JSONL tailing, panels, recorded runs |
| `test_decision_eval.py`, `test_holdout.py`, `test_no_transcripts.py` | evaluation harness, holdout, no ASR imports |

Run: `pytest` (quiet by default; `-o addopts=""` for the summary). Thorough properties: `HYPOTHESIS_PROFILE=thorough pytest tests/test_safety_properties.py`.

## 10.7 Startup order (what happens on `python -m air.dashboard`)

1. Streamlit starts `live.py` on `localhost:8501`, opens the browser.
2. The page renders the sidebar (input, device, backend toggle, view); nothing heavy loads in the Streamlit process.
3. **Start** spawns the pipeline child (Part 4, Section 5.1), which loads openSMILE, Silero, the ONNX encoder and bundles (10 to 30 s first time).
4. The page polls the child's JSONL each second.
