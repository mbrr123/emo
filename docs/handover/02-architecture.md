# Part 2. Complete system architecture

## 3.0 The whole system on one page

AIR is a single Python package, `air` (`src/air/`), that runs on one machine. In the demo it runs as **two operating-system processes**:

1. the **Streamlit dashboard process** (`python -m air.dashboard`), which draws the screen and never loads a model or opens the microphone; and
2. the **pipeline process** (`python -m air.pipeline --mic` or `<wav> --speed 1`), started by the dashboard as a child process, which does all the audio and model work and writes one JSON line per second.

Inside the pipeline process, one worker thread runs the per-second chain, a watchdog thread re-evaluates the safety controller every 250 ms, PortAudio's callback thread fills a ring buffer from the mic, an optional UDP thread listens for TTS start/end/stop, and short-lived threads call the local LLM.

```mermaid
flowchart TB
    subgraph UI["Process 1: Streamlit dashboard (localhost:8501)"]
        LV["live.py<br/>sidebar, Start/Stop,<br/>@st.fragment(run_every=1s)"]
        CV["call_view.py<br/>panels + timeline (Plotly)"]
        LP["live_proc.py<br/>LiveRun / RecordedRun<br/>tails JSONL"]
        LV --> CV
        LV --> LP
    end
    subgraph PIPE["Process 2: python -m air.pipeline"]
        MIC["MicSource<br/>(PortAudio callback thread)"] --> RB["RingBuffer<br/>30 s, float32 16 kHz"]
        FS["FileSource<br/>(paced replay thread)"] --> RB
        RB --> LOOP["pipeline thread<br/>CallPipeline.process_hop()<br/>once per 1 s hop"]
        WD["SafetyLoop watchdog thread<br/>tick every 0.25 s"] --> CTL
        UDP["UDP control thread<br/>127.0.0.1:port<br/>start / end / stop"] --> GATE
        LOOP --> GATE["HalfDuplexGate"] --> FE["FrontEnd"] --> EM["EmoteTracker"] --> GF["GuardedForecaster"] --> CTL["SafetyController"] --> HAM["Hamilton"]
        HAM -.-> EXP["Explainer thread<br/>(only on mode change)"]
        LOOP --> SINK["RecordSink<br/>JSONL (flushed per line)<br/>+ Parquet on close"]
    end
    LP -- "spawns (subprocess.Popen)" --> PIPE
    LP -- "UDP 'stop'" --> UDP
    SINK -- "runs/live/&lt;call&gt;.jsonl" --> LP
    EXP -. "HTTP POST localhost:11434 (Ollama)<br/>or :8080 (llama.cpp)" .-> LLM["Local Qwen3 server<br/>(optional, separate install)"]
    FILES["models/emote/*.joblib<br/>models/w2v2-msp-dim/model.onnx<br/>config/*.yaml"] --> PIPE
```

The same `CallPipeline` also runs headless from the command line (`python -m air.pipeline call.wav` or a folder), in evaluation scripts, and in tests. In fast replay there is no watchdog thread and no wall clock: the controller runs on call time.

## 3.1 Frontend architecture

**What it is.** A Streamlit app, `src/air/dashboard/live.py`, launched by `python -m air.dashboard` (`__main__.py`), which execs `streamlit run live.py --server.address localhost --server.port 8501 --theme.base light --client.toolbarMode minimal --browser.gatherUsageStats false`.

**How Streamlit works here.** Streamlit re-executes `live.py` top to bottom on every interaction. Long-lived objects live in `st.session_state` (the current `LiveRun` or `RecordedRun`). The main view is a function decorated `@st.fragment(run_every=1.0)` (`live_view`), so only that fragment re-renders once a second. Because classes defined inside `live.py` would be redefined on every rerun (breaking `isinstance`), `RecordedRun` and `LiveRun` live in `live_proc.py`.

**Structure.**

| Piece | File | What it renders |
|---|---|---|
| Sidebar | `live.py` | View (`Full call` / `EMOTE detail`), Input (`Microphone` / `Replay a recording` / `Open a finished run`), microphone picker (from `miccheck.input_devices()`), WAV picker or uploader (saved to `runs/uploads/`), checkboxes (light eGeMAPS model, show forecast, show controller line, whole-call timeline), Start/Open and Stop buttons, call-time slider for finished runs, a 3 s mic check expander. |
| Status line | `live.py: status_line` | Baseline banner (learning vs ready), call time, speech now, audio reliability (SNR in help), tick time (display lag in help), or the child's log tail if it died before the first tick. |
| Full call view | `live.py: full_call` + `call_view.py` | Four cards: EMOTE (`emote_card`), forecast (`forecast_fig`, `regime_text`), safety gate (`gate_card`, `allowed_chips`, `triggers_text`), HAMILTON (`hamilton_card`, `hamilton_text`, `scores_fig`). Then `call_timeline`: distress, +15 s forecast and confidence lines, plus lanes for EMOTE state, gate mode and executed action, with watchdog markers. |
| EMOTE detail view | `live.py: emote_detail` | State tile, distress gauge, arousal x valence trail (`av_plane`), timeline, detailed 5-way estimates, six indicator bars as baseline z (`indicators`). |

**Why it exists.** It is the only thing judges see, and the fallback if live audio fails ("Open a finished run" draws a saved JSONL with a slider and loads no models).

**Inputs.** JSONL records from the child process (Part 6 lists every field). **Outputs.** HTML/Plotly in the browser, and child-process control (start, UDP stop, terminate).

**Depends on it.** Nothing; it is the leaf. **Status.** Implemented (PRs #8 and #9, open). Full-call view not yet run on the laptop.

## 3.2 Backend architecture

There is no web backend. The "backend" is the pipeline process: a single-threaded per-tick chain plus helper threads, wired by `air.pipeline.CallPipeline`. The components are below in pipeline order. For each, the eight questions from the brief are answered.

### 3.2.1 Shared data contract (`src/air/contracts.py`)

1. **What.** Frozen pydantic v2 models (`extra="forbid"`) and enums, schema version `0.2.0`.
2. **Responsibility.** Define every object that crosses a module boundary, and `enforce()`.
3. **Why.** Parallel development against one interface; frozen objects can be shared between threads without copying; validation catches NaN and out-of-range values at construction.
4. **Receives.** N/A (a library).
5. **Processing.** Validation (`Field(ge=..., le=...)`), `ActionMask.strictest()`, `enforce(mask, proposed)`, `AcousticIndicators.from_observation()`, `SafetyDecision.to_record()`.
6. **Produces.** `Observation`, `QualityFlags`, `EmoteState`, `EmotionState`, `DetailedState`, `EmoteDetail`, `AcousticIndicators`, `Indicator`, `Forecast`, `Regime`, `Action`, `Mode`, `ActionMask`, `MODE_MASKS`, `Rule`, `SafetyDecision`.
7. **Depended on by.** Every module.
8. **Where.** `src/air/contracts.py`; tests in `tests/test_contracts.py`.

### 3.2.2 Audio input: sources and ring buffer (`air.audio.sources`, `air.audio.ring`)

1. **What.** `MicSource` (sounddevice / PortAudio input stream), `FileSource` (replay a file, paced or not), `RingBuffer` (30 s of float32 at 16 kHz, absolute sample positions).
2. **Responsibility.** Deliver 16 kHz mono float32 samples with a call clock.
3. **Why.** File replay and live mic share one code path, so the demo exercises exactly what the live system runs.
4. **Receives.** Device audio in 50 ms blocks (mic), or a file read by `soundfile`.
5. **Processing.** Down-mix to mono, polyphase resample (`scipy.signal.resample_poly`) when the device cannot open at 16 kHz; write into the ring; `wait_for(position)` blocks the reader; `Overrun` is raised if the reader falls more than 30 s behind.
6. **Produces.** Hops of 16,000 samples via `iter_ring_hops` (pipeline) or `stream_observations` (audio-only runner).
7. **Depended on by.** `air.pipeline.run` (`LiveCall`, `run_file`), `air.audio.runner`, `air.dashboard.miccheck`.
8. **Where.** `src/air/audio/sources.py`, `ring.py`, `runner.py`.

### 3.2.3 Half-duplex gate (`air.pipeline.gate.HalfDuplexGate`)

1. **What.** A mask over sample positions during which the assistant is speaking.
2. **Responsibility.** Stop the assistant's own voice (and echo) from being analysed as the borrower.
3. **Why.** Otherwise the VAD calls TTS "speech", EMOTE scores it, and the baseline learns it. Measured: 20/20 assistant-turn ticks reached EMOTE as speech without the gate, 0/20 with it.
4. **Receives.** The hop and its start sample; turn events (`agent_start`/`agent_end` live, or `add_turn(start_s, end_s)` from a `.turns.csv`).
5. **Processing.** Replaces samples in a turn plus a 0.3 s hold-off with Gaussian comfort noise at RMS 1e-4 (~-80 dBFS). Not zeros, because zeros trip the front end's digital-silence dropout (reliability 0, a fail-safe handoff after 10 s), and skipping hops would trip staleness. Reports turn ends so the front end can measure response latency.
6. **Produces.** The gated hop and the muted fraction; `turn_ends_before(pos)`.
7. **Depended on by.** `CallPipeline.process_hop`.
8. **Where.** `src/air/pipeline/gate.py`.

### 3.2.4 Audio front end (`air.audio.FrontEnd`)

1. **What.** The per-hop feature extractor.
2. **Responsibility.** Turn each 1 s hop into one `Observation` describing the trailing 5 s window.
3. **Why.** Separates signal processing from modelling; gives every downstream piece the same features and quality judgement.
4. **Receives.** 16,000 float32 samples; EMOTE's distress feedback (`set_distress_feedback`); agent turn ends (`mark_agent_turn_end`).
5. **Processing.** VAD on 32 ms chunks with hysteresis; openSMILE eGeMAPSv02 LLDs on the hop with 0.5 s left context, kept for 5 s; window statistics (mean, std, p20, p50, p80) over speech frames (voiced frames for `*_sma3nz` descriptors); speech rate by syllable nuclei; pauses; quality and reliability; adaptive baseline update and z-scores. Details in Part 5.
6. **Produces.** `Observation` (features ~`<LLD>__<stat>` and `<LLD>__<stat>__bz`, six gauges in display units, six gauge z-scores, quality, reliability, baseline flags); also `window_audio()` (the raw 5 s, for wav2vec2), `last_stage_ms`, `last_freeze_reasons`, `last_baseline_update`.
7. **Depended on by.** EMOTE, the pipeline, offline feature extraction (`air.emote.extract` runs every training clip through the same `FrontEnd`).
8. **Where.** `src/air/audio/frontend.py`, `vad.py`, `features.py`, `speech_rate.py`, `quality.py`, `baseline.py`, `config.py`, `config/audio.yaml`.

### 3.2.5 EMOTE (`air.emote.EmoteTracker`)

1. **What.** The perception agent: pretrained wav2vec2 encoder plus our LightGBM heads, with smoothing, abstention and calibration logic.
2. **Responsibility.** Estimate the caller's current state, distress probability, confidence, arousal, valence, detailed state; provide the baseline freeze signal.
3. **Why.** The only component that turns acoustics into meaning.
4. **Receives.** `Observation` and the last 3 s of audio (`encoder_window_s`).
5. **Processing.** Encoder → A/D/V + 1024-d embedding; build the feature vector (eGeMAPS stats, baseline z only once ready, A/D/V, deltas vs caller median, embedding PCA); predict with the w2v2 bundle (or eGeMAPS bundle if the encoder or audio is missing); temperature-scaled state probabilities; isotonic-calibrated distress, optional pretrained blend, Bayes prior shift to 0.25; confidence = calibrated P(correct) × speech × reliability × baseline × backend factors; EMA smoothing (0.5); abstain to `uncertain` below 0.4; hold and decay during silence. Details in Part 5.
6. **Produces.** `EmoteState`; `baseline_feedback(state)` for the front end.
7. **Depended on by.** Forecaster, safety controller, HAMILTON, records, dashboard.
8. **Where.** `src/air/emote/model.py` (runtime), `encoder.py`, `features.py`; training in `train.py`, `extract.py`, `labels.py`; evaluation in `benchmark.py`, `eval_stream.py`, `report.py`; CLI `worker.py`.

### 3.2.6 Forecaster (`air.forecast`)

1. **What.** `ParticleForecaster` (1,000 particles), `PersistenceForecaster`, `EwmaForecaster`, wrapped in `GuardedForecaster`.
2. **Responsibility.** Attach `EmoteState.forecast`: P(distress within 5/15/30 s), 10th to 90th percentile bands, regime probabilities.
3. **Why.** The original core idea, kept as an advisory fallback by MBRR's 10 Dec decision.
4. **Receives.** `EmoteState` each tick.
5. **Processing.** Transition by a second-order expansion of `expm(m·A·dt)`; weigh by a Gaussian on y = (logit distress, arousal) with per-caller offset and AR(1) residual; systematic resampling when ESS < 50%; closed-form horizon probability per particle. Details in Part 5.
6. **Produces.** `Forecast`, or nothing (the guard never raises; disables itself after 3 failures or slow steps > 50 ms).
7. **Depended on by.** Nobody for decisions under `forecast_policy: advisory`. Displayed by the dashboard; logged; read by HAMILTON's `forecast_rise` feature (HAMILTON reads `state.forecast.p_distress_15s` if present, so the forecast can change *which allowed action* HAMILTON ranks first, though never the mask; see Part 8, item A-3).
8. **Where.** `src/air/forecast/filter.py`, `guard.py`, `params.py`, `fit.py`, `collect.py`, `compare.py`; `config/forecast.yaml`.

### 3.2.7 Safety controller (`air.safety`)

1. **What.** `SafetyController` (thread-safe deterministic state machine) and `SafetyLoop` (watchdog thread).
2. **Responsibility.** Decide the mode (`normal`, `deescalate`, `handoff`) and thus the action mask; fail safe.
3. **Why.** Auditable, testable protection that never waits on a model or the LLM.
4. **Receives.** `observe(state, now)` from the pipeline; `report_fault(reason)` from the pipeline on exceptions; `tick(now)` from the pipeline and the watchdog.
5. **Processing.** Rules in priority order (fail-safe, distress k-of-n, sustained low confidence, rising risk, normal), hysteresis, handoff latch. Details in Part 5.
6. **Produces.** `SafetyDecision` (mode, mask, rule, reason, triggers, latched, emote_seq).
7. **Depended on by.** HAMILTON, records, dashboard, `enforce()`.
8. **Where.** `src/air/safety/controller.py`, `loop.py`, `config.py`; `config/safety.yaml`. Must not import `air.hamilton` or any LLM client (`tests/test_safety_isolation.py`).

### 3.2.8 HAMILTON (`air.hamilton`)

1. **What.** A deterministic ranker plus an asynchronous explainer.
2. **Responsibility.** Choose the best action inside the mask; produce an explanation and suggested line for the human.
3. **Why.** Judgement inside the safe set (for example, offer restructuring during payment talk, slow down while distress is rising), without the power to widen it.
4. **Receives.** `SafetyDecision`, `EmoteState` (or `None`), the script step, the time.
5. **Processing.** Features (distress, forecast rise, recency, uncertainty, trend, sustained, script step) → linear scores per allowed action → best (ties to stricter) → `enforce()`; on mode change, template explanation now and an LLM request in a thread.
6. **Produces.** `HamiltonOutput` (proposed, executed, ranking with per-feature contributions, explanation).
7. **Depended on by.** Records, dashboard, and (in a full deployment) the speaking assistant, which must act only on `executed`.
8. **Where.** `src/air/hamilton/ranker.py`, `agent.py`, `explain.py`, `llm.py`, `config.py`; `config/hamilton.yaml`.

### 3.2.9 Pipeline orchestration and records (`air.pipeline`)

1. **What.** `CallPipeline` (per call), `run_file`, `run_batch`, `LiveCall`, `run_mic`, `RecordSink`, `build_record`, `summarize`, CLI.
2. **Responsibility.** Run one tick through every stage in a fixed order, turn exceptions into controller faults, time each stage, write records.
3. **Why.** One place that defines the order and the failure semantics; the same code for batch evaluation, paced replay and live mic.
4. **Receives.** Hops and their sample positions; sidecar files (`.turns.csv`, `.labels.csv`).
5. **Processing.** See Part 4.
6. **Produces.** `runs/<call>.jsonl` (flushed per line), `runs/<call>.parquet`, and for folders `all_ticks.parquet` and `summary.csv`; a summary dict.
7. **Depended on by.** The dashboard (child process), evaluation (`air.evaluation.decisions --ticks`).
8. **Where.** `src/air/pipeline/`.

## 3.3 Database architecture

**There is no database.** No SQL, no NoSQL, no ORM, no migrations. Persistent state is files:

| Kind | Location | Format | Git |
|---|---|---|---|
| Thresholds and weights | `config/*.yaml` | YAML, validated by pydantic/dataclasses | committed |
| Trained heads | `models/emote/emote_w2v2.joblib`, `emote_egemaps.joblib` | joblib pickle of `air.emote.model.Bundle` | ignored (copies in project files `models/emote/`) |
| Pretrained encoder | `models/w2v2-msp-dim/model.onnx` | ONNX | ignored (download) |
| Raw corpora | `data/raw/` | WAV/FLAC + CSV | ignored |
| Extracted training features | `data/interim/emote/<corpus>_labels.csv`, `_egemaps.parquet`, `_w2v2.npz` | CSV, Parquet, NumPy | ignored |
| Forecaster tick tables | `data/interim/forecast/{calib,test}.parquet` | Parquet | ignored |
| Per-call run records | `runs/**/<call>.jsonl`, `.parquet`, `summary.csv`, `all_ticks.parquet`, `<call>.log` | JSONL / Parquet / CSV / text | ignored |
| Reports | `eval/*.md`, `eval/*.json` | Markdown / JSON | committed |

Call state (baseline, filter particles, controller latch) is in memory per call and discarded at the end. The original plan's "Parquet for dataset storage" is met by the above.

## 3.4 AI architecture

```mermaid
flowchart LR
    subgraph Pretrained["Pretrained, frozen"]
        SV["Silero VAD<br/>(torch JIT)"]
        W2["audEERING wav2vec2-large-robust<br/>MSP-dim (ONNX)"]
        Q3["Qwen3 4B/1.7B<br/>(Ollama / llama.cpp, optional)"]
    end
    subgraph Ours["Trained by us (LightGBM + sklearn)"]
        SH["state head<br/>3 classes + temperature"]
        DH["distress head<br/>+ isotonic + blend + Platt"]
        DT["detail head<br/>5 classes + temperature"]
        CC["confidence calibrator<br/>isotonic"]
        PCA["embedding PCA 64<br/>+ delta PCA 64"]
        AV["eGeMAPS A/V regressors<br/>(fallback only)"]
    end
    subgraph Stat["Statistical, fitted or prior"]
        PF["particle filter<br/>emissions fitted, rates prior"]
    end
    subgraph Det["Deterministic code (not AI)"]
        BL["adaptive baseline"]
        CTL["safety controller"]
        RK["HAMILTON ranker"]
        TPL["template explanations"]
    end
    SV --> BL
    W2 --> PCA --> SH & DH & DT
    BL --> SH & DH & DT
    SH --> CC
    DH --> PF --> CTL
    DH --> CTL --> RK --> TPL
    RK -.-> Q3
```

Part 5 is the full treatment. The short version of what is AI and what is not:

- **Learned models:** Silero VAD, wav2vec2, our LightGBM heads and calibrators, the fitted emission model of the particle filter, Qwen3.
- **Deterministic code:** the baseline, quality scoring, speech rate, the safety controller, HAMILTON's ranker (a hand-weighted linear function, not trained), `enforce()`, templates, the half-duplex gate.

There is one "agentic" LLM touchpoint (explanations) and it is optional.

## 3.5 External integrations

| Integration | Direction | When | Required? |
|---|---|---|---|
| Zenodo record 6221127 (wav2vec2 ONNX zip) | download | setup (`air.emote.fetch model`) | Yes for the w2v2 backend; the eGeMAPS bundle runs without it |
| Zenodo record 1188976 (RAVDESS) | download | training/eval only | No at runtime |
| GitHub `CheyneyComputerScience/CREMA-D` (raw + LFS media) | download | training/eval only | No at runtime |
| MELD, LibriSpeech (Hugging Face / openslr.org) | manual download in the cloud thread | eval only; the code reads local folders | No |
| Silero VAD model | bundled in the `silero-vad` pip package | first `SileroVad()` | No (energy VAD fallback) |
| Ollama `/api/chat` or llama.cpp `/v1/chat/completions` on localhost | HTTP POST | on mode change, if `llm=True` | No (templates) |
| PortAudio (via sounddevice) | OS audio | mic mode | Only for live mic |
| GitHub Actions | CI | push to main / PR | No |

No paid API, no cloud inference, no telemetry (Streamlit usage stats disabled). Part 10 documents each one in detail.

## 3.6 Internal services

None in the network-service sense. The internal "services" are in-process objects plus one local protocol:

- **UDP control channel** (`LiveCall._control`): datagrams `start`, `end`, `stop` to `127.0.0.1:<port>`. Used by the dashboard (to stop the child cleanly) and intended for a TTS assistant (to drive the half-duplex gate).
- **JSONL tailing** between pipeline and dashboard (`LiveRun.poll()` reads complete lines from a byte offset).

## 3.7 Data processing components

Online: gate → VAD → LLDs → window statistics → speech rate → quality → baseline → EMOTE → forecaster → controller → HAMILTON → records. Offline: `fetch` → `extract` (through the live `FrontEnd`) → `train` → `report`; `benchmark`; `eval_stream`; `forecast.collect` → `forecast.fit` → `forecast.compare`; `evaluation.decisions`; `evaluation.calm_calls`; `evaluation.demo_calls`; `pipeline.democall`. Part 4 and Part 9 cover each.

## 3.8 Authentication and authorization

**None, by design for a single-user local demo.** The dashboard binds to `localhost` only (commit `1da81ff`), so other machines on the network cannot open it. There are no users, sessions, tokens, roles or API keys. The UDP control port binds to `127.0.0.1`, unauthenticated; any local process can send `stop`. The LLM servers are expected on localhost and are called without credentials. No secrets exist in the repository (`.env` is git-ignored and unused). Part 12 discusses what production would need.

## 3.9 Background processes

| Thread / process | Created by | Lifetime | Purpose |
|---|---|---|---|
| Pipeline child process | `LiveRun.start` (`subprocess.Popen`) | one call | all audio and model work |
| `air-pipeline` thread | `LiveCall.start` | one call | per-hop loop |
| `safety-watchdog` thread | `SafetyLoop.start` (mic mode only) | one call | ticks the controller every 0.25 s, writes a `watchdog` record if the mode changes while the pipeline produced nothing for > 1.5 s |
| `air-control` thread | `LiveCall.start` if `control_port` | one call | UDP start/end/stop |
| PortAudio callback | sounddevice | stream lifetime | writes mic blocks into the ring |
| `file-source` thread | `FileSource.start` (paced replay) | one file | writes the file into the ring at real time × speed |
| `hamilton-explain` + `hamilton-llm` threads | `Explainer.request` | ≤ ~3 s each | LLM call with timeout |

No cron jobs, queues, schedulers or daemons. All threads are daemon threads.

## 3.10 Communication between components

```mermaid
sequenceDiagram
    participant Mic as MicSource (PortAudio)
    participant Ring as RingBuffer
    participant P as pipeline thread
    participant FE as FrontEnd
    participant EM as EmoteTracker
    participant FC as GuardedForecaster
    participant SC as SafetyController
    participant WD as watchdog thread
    participant H as Hamilton
    participant X as Explainer thread
    participant S as RecordSink
    Mic->>Ring: write(50 ms blocks)
    P->>Ring: wait_for(pos+16000), read()
    P->>FE: process_hop(gated hop) 
    FE-->>P: Observation
    P->>EM: update(obs, window_audio)
    EM-->>P: EmoteState
    P->>FE: set_distress_feedback(baseline_feedback)
    P->>FC: attach(state)
    FC-->>P: state (+forecast)
    P->>SC: observe(state, now) then tick(now)
    SC-->>P: SafetyDecision
    loop every 0.25 s
        WD->>SC: tick(monotonic)
    end
    P->>H: step(decision, state, script_step)
    H-->>P: HamiltonOutput (executed = enforce(mask, proposed))
    H--)X: request(ctx) on mode change
    X--)H: explanation (later, if valid)
    P->>S: write(record) → JSONL line flushed
```

All in-process communication is direct method calls with pydantic objects; there is no serialization until the record is written. Between processes: JSONL file (pipeline → dashboard), UDP (dashboard → pipeline), process exit code and log file.

## 3.11 Deployment and infrastructure

There is no server deployment. Three environments exist:

| Environment | What runs there | How it is set up |
|---|---|---|
| **MBRR's Windows laptop** (`C:\Users\Dell\emo`, Python 3.12.10 venv) | The live demo: dashboard + pipeline + mic | `setup_windows.bat` → `scripts/windows/setup.ps1`: Python 3.12 (winget if missing), `.venv`, `pip install -r requirements-windows.txt` (pinned), `pip install -e . --no-deps`, `python -m air.emote.fetch model` (~610 MB), copy bundles from `%USERPROFILE%\Downloads` (or `-Bundles`), self-test, list mics. `run_demo.bat` starts the dashboard. |
| **Cloud containers** (Claude Code threads) | Development, training, evaluation, CI-equivalent runs | `pip install -e ".[dev,audio,emote,dashboard,hamilton]"`, network allow-list (Zenodo, Hugging Face CDN, openslr added on request) |
| **GitHub Actions** (`.github/workflows/ci.yml`) | `ruff check .` (3.11) and `pytest -ra` (3.11 and 3.12) on push to main and on PRs | CPU torch from the PyTorch index, then the extras; tests needing models skip themselves |

Which branch is checked out on the laptop was not inspected for this document (the laptop folder `C:\Users\Dell\emo` is not one of the folders this thread may read). Check with `git -C C:\Users\Dell\emo branch --show-current` before the demo.
