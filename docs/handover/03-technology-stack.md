# Part 3. Complete technology stack

## 4.0 Where versions come from

There are three sources of version truth, and they differ on purpose:

| Source | Role | Kind of pin |
|---|---|---|
| `pyproject.toml` | The package and its optional extras (`audio`, `emote`, `dashboard`, `hamilton`, `dev`) | Minimums (`>=`) |
| `requirements-windows.txt` | The demo laptop (Python 3.12, CPU) | Exact (`==`) |
| `eval/` bundles' training environment | scikit-learn and LightGBM must match the versions used to pickle `models/emote/*.joblib` | Exact, mirrored in the Windows file (scikit-learn 1.10.0, lightgbm 4.7.0) |

The cloud test run for this document resolved the extras to the same versions as the Windows pins for the libraries checked (torch 2.15.0, lightgbm 4.7.0, scikit-learn 1.10.0, opensmile 2.6.0, silero-vad 6.3, streamlit 1.68.0) plus hypothesis 6.173.2.

## 4.1 Languages, runtime and packaging

| Technology | Version | Purpose in AIR | Why chosen | Limits | Status |
|---|---|---|---|---|---|
| Python | `requires-python >=3.10`; CI 3.11 and 3.12; laptop 3.12.10 | Everything | Team language; ML ecosystem | GIL: the per-tick chain is single-threaded; heavy work (onnxruntime, openSMILE, torch) releases the GIL in native code | Implemented |
| setuptools + `src/` layout | `setuptools>=68` | `pip install -e .` makes `air` importable | Standard | None relevant | Implemented |
| PowerShell + batch | Windows built-in | Laptop setup and launchers | One double-click setup for a non-developer machine | Windows only; execution policy may block (`-ExecutionPolicy Bypass` used) | Implemented |
| YAML (PyYAML) | `pyyaml>=6.0`; pinned 6.0.4 | All thresholds and weights in `config/` | Human-editable, reviewable in one place | Typos are caught only because loaders reject unknown keys | Implemented |

## 4.2 Core data and validation

| Technology | Version | Where | What it does for us | Alternatives / notes | Status |
|---|---|---|---|---|---|
| **pydantic v2** | `>=2.5`; pinned 2.14.4 | `contracts.py`, `safety/config.py`, `hamilton/config.py`, `forecast/params.py` | Frozen, `extra="forbid"` models for every cross-module object; range validation (`ge`, `le`) catches NaN/out-of-range at construction; `model_dump_json` for records; `model_construct` used in tests to bypass validation and prove the controller re-validates | dataclasses are used for the audio config (`air.audio.config`) with a manual unknown-key check | Implemented |
| **NumPy** | `>=1.26`; pinned 2.5.5 | Everywhere | Arrays for audio, features, particle filter | — | Implemented |
| **SciPy** | `>=1.11`; pinned 1.18.1 | `resample_poly` (resampling), `find_peaks` (speech rate), `butter`/`sosfilt` (telephone simulation), `minimize_scalar` (temperature scaling), `ks_2samp`/`wasserstein_distance` (forecast report) | Standard numerical tools | — | Implemented |
| **pandas** | `>=2.1`; pinned 3.1.2 | Training tables, evaluation, records → Parquet | Group-by speaker, joins | Only in offline code, records sink and dashboard helpers | Implemented |
| **pyarrow** | `>=15`; pinned 26.0.1 | Parquet read/write | Columnar, typed, fast; the plan's "Parquet" choice | — | Implemented |
| **joblib** | `>=1.3`; pinned 1.6.0 | Saving/loading `Bundle` objects (`compress=3`) | Pickles sklearn/LightGBM objects efficiently | Pickle: version-coupled and unsafe to load from untrusted sources (Part 12) | Implemented |

## 4.3 Audio and signal processing

| Technology | Version | Where | What it does for us | Why / alternatives | Limits | Status |
|---|---|---|---|---|---|---|
| **openSMILE** (`opensmile` Python package, audEERING) | `>=2.5`; pinned 2.6.0 | `air.audio.features.LldExtractor` | eGeMAPSv02 **low-level descriptors** (25 LLDs at 10 ms: F0 in semitones from 27.5 Hz, loudness, jitter, shimmer, HNR, formants, spectral slope, alpha ratio, Hammarberg index, MFCC 1-4, etc.). We do our own window statistics instead of openSMILE functionals | The research-standard minimal acoustic parameter set (Eyben et al. 2016); the plan named it | Research / non-commercial licence; must be replaced for production | Implemented |
| **Silero VAD** (`silero-vad`) | `>=5.1`; pinned 6.3 | `air.audio.vad.SileroVad` | Speech probability per 32 ms chunk (512 samples) | Robust neural VAD, small, MIT. Fallback `EnergyVad` (noise-floor tracker) if torch or the model fails, and for synthetic tests | Rejects synthetic vowels (by design); needs torch | Implemented |
| **PyTorch** (CPU) | pinned 2.15.0 (Windows); CI installs from the PyTorch CPU index | Only to run Silero VAD | Silero ships as a TorchScript model | Largest dependency; `torch.jit.load` deprecation warning seen in tests | Implemented |
| **sounddevice** (PortAudio) | `>=0.4`; pinned 0.5.6 | `MicSource`, `miccheck` | Mic capture in 50 ms blocks; device listing | Cross-platform; on Windows the MME entry of a mic is the most forgiving | Overflow count `status_errors` is recorded but not used (Part 8) | Implemented |
| **soundfile** (libsndfile) | `>=0.12`; pinned 0.14.0 | `load_audio`, democall writers, miccheck recorder | Read/write WAV/FLAC | — | — | Implemented |
| **praat-parselmouth** | `>=0.4`; pinned 0.4.7 | Listed in the `audio` extra and Windows pins | **Not imported anywhere in `src/`** (checked). Probably intended for Praat-based pitch/speech-rate; superseded by openSMILE + own syllable-nuclei code | Unused dependency (Part 8) | Installed, unused |

## 4.4 Machine learning

| Technology | Version | Where | What it does for us | Why chosen | Limits | Status |
|---|---|---|---|---|---|---|
| **audEERING wav2vec2-large-robust-12-ft-emotion-msp-dim** | Zenodo record 6221127, file `w2v2-L-robust-12.6bc4a7fd-1.1.0.zip` | `air.emote.encoder.W2v2Encoder` | Arousal, dominance, valence (0..1 → rescaled to −1..1) and a 1024-d mean-pooled hidden state, from the trailing 3 s | Trained on MSP-Podcast (natural speech), the strongest open dimensional SER model; valence from eGeMAPS alone is weak | CC BY-NC-SA 4.0 (non-commercial); ~610 MB; the costliest step (~0.25 s for 3 s of audio on 4 cores) | Implemented |
| **ONNX Runtime** | `>=1.17`; pinned 1.32.0 | Runs the encoder, `CPUExecutionProvider` | No torch dependency for the big model; HF weights were blocked in the cloud, Zenodo ONNX was not | CPU only as configured | Implemented |
| **LightGBM** | `>=4.0`; pinned 4.7.0 | State, detail and distress classifiers; A/V regressors (fallback bundle) | Gradient-boosted trees: strong on tabular, handle NaN natively (we use NaN for "baseline not ready"), fast to train (~1 min) and to predict | Plan choice | Overfits acted data (Part 8) | Implemented |
| **scikit-learn** | `>=1.4`; pinned 1.10.0 | PCA (64 comps), IsotonicRegression (distress and confidence calibration), LogisticRegression (pretrained blend, zero-shot benchmark, Platt), metrics (AUROC, F1, Brier, confusion) | Standard | Unpickling across versions warns and may change results; the self-test fails loudly on a mismatch | Implemented |
| **Qwen3 (4B, or 1.7B on weak laptops)** | Model tag `qwen3:4b` in `config/hamilton.yaml` | `air.hamilton.llm` via Ollama or llama.cpp | Two-sentence explanation + suggested empathetic line on mode change | Local, Apache 2.0, small enough for a laptop; the plan named Qwen3-4B | **Never run against a real model in this project**; not installed by the Windows setup | Implemented, unverified |
| **Ollama** / **llama.cpp `llama-server`** | Any recent; not pinned | HTTP on localhost | Serve Qwen3 with JSON-schema-constrained output | Ollama is easiest; llama.cpp is lighter | Separate install, not scripted | Integration code only |
| **httpx** | `>=0.27` (`hamilton` extra) | `OllamaBackend`, `LlamaCppBackend` | HTTP client with per-request timeout | Imported lazily so the ranker and tests never need it | Not in `requirements-windows.txt`, so the laptop cannot use the LLM without `pip install httpx` (Part 8) | Implemented |

## 4.5 Statistics and algorithms written by us (no library)

| Technique | Where | Purpose |
|---|---|---|
| Robust median / MAD z-scores with scale floors and ±6 clip | `air.audio.baseline` | Per-caller baseline |
| de Jong & Wempe (2009) syllable-nuclei speech rate | `air.audio.speech_rate` | Words-free speech rate |
| Temperature scaling (bounded scalar NLL minimisation) | `air.emote.train._temperature` | Calibrate state and detail heads |
| Bayes prior shift in log-odds | `EmoteTracker._prior_shift` | Remove the acted corpora's distress base rate |
| Exponential moving average (weight 0.5) and confidence decay 0.97/s | `EmoteTracker.update` | Smooth overlapping windows; hold during silence |
| Sequential Monte Carlo (bootstrap particle filter, systematic resampling, ESS < 50%) | `air.forecast.filter` | Forecast |
| Deterministic finite-state machine with hysteresis and latch | `air.safety.controller` | Safety |
| Hand-weighted linear scoring | `air.hamilton.ranker` | Action ranking |
| Least-squares slope | `air.hamilton.ranker.temporal_context` | Distress trend |
| Speaker-level bootstrap | `air.emote.train.speaker_bootstrap_auc`, `air.evaluation.decisions` | Confidence intervals |
| G.711-style telephone simulation | `air.emote.benchmark.telephone` | Channel stress test and augmentation |

## 4.6 User interface

| Technology | Version | Where | Purpose | Limits | Status |
|---|---|---|---|---|---|
| **Streamlit** | `>=1.37`; pinned 1.68.0 | `air.dashboard.live` | The live screen; `st.fragment(run_every=1.0)` for 1 Hz redraws without rerunning the page | Whole-script reruns; needs care with object identity (hence classes in `live_proc.py`) | Implemented |
| **Plotly** | `>=5.20`; pinned 7.2.0 | Gauges, A/V plane, timelines, score bars, forecast fan | Interactive charts inside Streamlit | Redrawing every second costs CPU on the laptop | Implemented |
| HTML/CSS snippets | `call_view.py` | Coloured cards, chips; all dynamic text escaped with `html.escape` | — | — | Implemented |

## 4.7 Testing, quality and CI

| Technology | Version | Where | Purpose | Status |
|---|---|---|---|---|
| **pytest** | `>=8.0` | `tests/` (25 files, 208 tests) | Unit, integration, fault injection | Implemented; 207 pass, 1 skip (12 Dec) |
| **Hypothesis** | `>=6.100` | `tests/test_safety_properties.py` | Property tests over random event streams (300 examples default; `HYPOTHESIS_PROFILE=thorough` = 10,000) | Implemented |
| **ruff** | `>=0.5` | `pyproject.toml [tool.ruff]`: rules E, F, W, I, B, UP; ignore E501, E731; line length 120 | Lint and import order | Implemented, clean; `ruff format` deferred |
| **GitHub Actions** | `actions/checkout@v4`, `actions/setup-python@v5` | `.github/workflows/ci.yml` | Lint job + test matrix 3.11/3.12 | Implemented (open PR #10) |
| **Playwright** | cloud only | Used by the dashboard thread to screenshot the UI | Not a project dependency | Tooling only |

## 4.8 Data sets

| Corpus | Licence | What it is | Used for | Status |
|---|---|---|---|---|
| CREMA-D | ODbL (data), DbCL | 91 actors, 6 emotions, intensity levels, crowd ratings incl. voice-only | Train (51 actors), calibration (14), test (18), locked (8) | Used |
| RAVDESS (speech) | CC BY-NC-SA 4.0 | 24 actors, acted | Cross-corpus test only; actors 19-24 locked | Used |
| MELD | GPL-3.0 | Friends TV dialogue, 7 emotions | Non-acted test (test split); dev split locked; **train split being added to training tonight** | Used (test); in progress (train) |
| LibriSpeech | CC BY 4.0 | Read audiobooks, neutral | False alarms on calm speech (dev-clean), test-clean locked | Used |
| MBRR's synthetic Monte Carlo dataset | — | Simulated trajectories | Was meant to drive forecasting | **Abandoned** (never pushed; judged fictional) |
| MSP-Podcast, MSP-Conversation, IEMOCAP, SEMAINE, RECOLA | Academic EULAs | Natural / dyadic emotional speech | Considered for dynamics and generalisation | Not used (licence process, blocked in cloud) |
| Mozilla Common Voice | CC0 | Read speech incl. Indian English | Considered for calm-speech false alarms | Not used (now needs sign-in) |
| Team role-play recordings | Team consent | Demo-setup calls | Recommended repeatedly for recalibration | Not recorded |

## 4.9 Development and infrastructure tools

| Tool | Purpose | Notes |
|---|---|---|
| GitHub (`mbrr123/emo`) | Code, PRs | Default branch `main` |
| Claude Code cloud threads | Wrote the code, trained models, ran evaluations | Each workstream in a thread; PRs stacked |
| Remote Control / folder access to MBRR's laptop | Installed and updated the demo on Windows | Folders `C:\Users\Dell\Downloads` and `C:\Users\Dell\Airassistance` approved |
| Codex | Named in MBRR's original stack | No evidence in the repo of Codex-authored commits; all commits are by "Claude" |
| winget | Installs Python 3.12 on the laptop if missing | — |

## 4.10 How the technologies fit together

```mermaid
flowchart LR
    PA["PortAudio / sounddevice"] --> NP["NumPy ring buffer"]
    SF["soundfile + SciPy resample"] --> NP
    NP --> SV["Silero VAD (torch)"]
    NP --> OS["openSMILE eGeMAPS LLDs"]
    NP --> ORT["onnxruntime: wav2vec2"]
    SV & OS --> PY["our Python: window stats,<br/>speech rate, quality, baseline"]
    PY & ORT --> LGB["LightGBM heads + sklearn<br/>PCA / isotonic / logistic"]
    LGB --> PF["NumPy particle filter"]
    PF --> PYD["pydantic contract objects"]
    PYD --> SAFE["controller + ranker (pure Python)"]
    SAFE -.-> HX["httpx → Ollama/llama.cpp → Qwen3"]
    SAFE --> PQ["JSON lines + pandas/pyarrow Parquet"]
    PQ --> ST["Streamlit + Plotly"]
```
