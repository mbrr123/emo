# Part 14. Developer knowledge checklist

For each item: **what** to know, **why** it matters here, **where** it shows up in this repo, and whether it is **essential** (needed to run, explain or debug the demo) or **advanced** (needed to change models or the safety design).

## 15.1 Conceptual

| Know | Why | Where | Level |
|---|---|---|---|
| Paralinguistics: arousal, valence, dominance; prosody (pitch, loudness, rate), voice quality (jitter, shimmer, HNR) | the whole system reads *how* people speak, not *what* | `audio/features.py`, `contracts.AcousticIndicators` | Essential |
| Why no transcripts | privacy promise and problem statement | `test_no_transcripts.py` | Essential |
| Per-speaker normalisation (baselines, z-scores, median/MAD) | the same pitch means different things for different callers | `audio/baseline.py` | Essential |
| Calibration (isotonic, Platt, temperature), ECE, AUROC, macro-F1 | probabilities feed thresholds; must mean what they say | `emote/train.py`, reports | Essential |
| Speaker-independent evaluation, data leakage, locked test sets | acted corpora have few speakers; leaks inflate scores | `holdout.py`, `config/demo_holdout.yaml` | Essential |
| Domain shift (acted → real, clean → phone) | the biggest accuracy risk | `emote/benchmark.py` | Essential |
| Fail-safe design, hysteresis, latching, k-of-n rules, watchdogs | how the safety controller behaves | `safety/` | Essential |
| Bayesian filtering / particle filters, CTMCs | to understand or fix the forecaster | `forecast/filter.py` | Advanced |
| Prior shift (log-odds correction for a different base rate) | the 0.25 distress prior | `emote/model.py` | Advanced |
| Responsible collections: vulnerability, de-escalation, human handoff | what actions mean to a borrower | `hamilton/`, README | Essential |

## 15.2 Programming

| Know | Where | Level |
|---|---|---|
| Python 3.10+ typing, dataclasses, `from __future__ import annotations` | everywhere | Essential |
| pydantic v2 models, validators, `model_copy`, `model_dump_json` | `contracts.py`, configs | Essential |
| NumPy vectorisation; SciPy signal (resample_poly, filters) | front end, forecaster | Essential |
| pandas + pyarrow Parquet | evaluation | Essential |
| Threads, locks, events, daemon threads; `subprocess`; UDP sockets | `pipeline/run.py`, `safety/loop.py`, `dashboard/live_proc.py` | Essential |
| argparse CLIs, `python -m` packages | every `__main__.py` | Essential |
| pytest fixtures, monkeypatch; Hypothesis strategies and profiles | `tests/` | Essential |
| ruff | CI | Essential |
| LightGBM, scikit-learn pipelines (PCA, isotonic, logistic), joblib pickles | `emote/train.py`, `model.py` | Advanced |
| onnxruntime sessions | `emote/encoder.py` | Advanced |

## 15.3 Architecture

- The chain EMOTE → (forecast, advisory) → controller → HAMILTON → enforce, and *why* the controller is the only component that chooses the mode. Essential. Part 2, Part 4.
- Two processes in the demo (Streamlit UI and pipeline child) talking through a JSONL file and UDP. Essential. Part 2 §3.0.
- Clocks: call time in fast replay vs monotonic wall time live; why fast replay runs the controller on call time. Essential. `pipeline/pipeline.py`.
- Fault isolation: what raises vs what lowers reliability; sticky faults. Essential. Part 4 §5.3.
- Contracts as the integration boundary; bump the schema version on change. Essential.

## 15.4 Backend (pipeline)

- `CallPipeline.step` line by line. Essential.
- Half-duplex gate and why muted audio is comfort noise, not zeros. Essential.
- `RecordSink` format and flush behaviour. Essential.
- `run_batch` outputs and sidecar files. Essential.
- Ring buffer overrun handling and its time drift. Advanced.

## 15.5 Frontend (dashboard)

- Streamlit rerun model: the script reruns on each interaction; `st.session_state`; `@st.fragment(run_every=1.0)`. Essential. `dashboard/live.py`.
- Why classes used across reruns must live outside `live.py` (`isinstance` breaks). Essential.
- Plotly figures in `call_view.py`. Advanced.
- Screen sizes: designed for 1600×1000; collapse sidebar or zoom at 1366×768. Essential for the demo.

## 15.6 Database

- There is none. Know the file layout instead: `runs/`, `models/`, `data/interim/`, `eval/`. Part 6 §7.6 to 7.7. Essential.

## 15.7 APIs

- Local LLM HTTP calls (Ollama, llama.cpp), JSON-schema constrained output, timeouts. Advanced. `hamilton/llm.py`.
- UDP control words. Essential.

## 15.8 AI

- Which model does what (Part 5 §6.0) and which numbers to quote with which caveats. Essential.
- How to retrain and rebuild reports (Part 11 §12.5). Advanced.
- Abstention and confidence discounts. Essential.
- Why the forecaster is advisory (worse than persistence). Essential.
- LLM safety constraints (no identifiers, banned phrases, no decision power). Essential.

## 15.9 Data flow

- Observation → EmoteState → SafetyDecision → HamiltonOutput → record. Essential. Part 6.
- Where baseline z-scores come from live vs offline (`offline_baseline_z`). Advanced.
- Labels and how acted emotions map to the three states. Essential (judges will ask).

## 15.10 Debugging

| Symptom | First look |
|---|---|
| Handoff early in a calm call | record columns `rule`, `distress_prob`, `confidence`, `baseline_ready`; F1/F2 in Part 8 |
| Handoff with rule `1_failsafe` | `reason`: stale / fault text / reliability; the child's `runs/live/<call>.log` |
| Nothing on screen | dashboard error box with log tail; `selftest` |
| Everything `uncertain` | `voiced_ratio`, `audio_reliability`, mic levels (`miccheck`) |
| Slow ticks | `frontend_ms`, `emote_ms`, `total_ms` columns; try `--egemaps-only` |
| scikit-learn warning or crash loading bundles | version pins (Part 11 §12.2) |
| LLM never used | `--llm` not passed, `httpx` missing, server not running; `python -m air.hamilton` |

## 15.11 Deployment

- Windows setup script, pinned requirements, where bundles and the ONNX go, mic privacy settings. Essential. Part 11 §12.3.
- CI workflow. Essential.

## 15.12 Security

- No secrets; local-only bindings; pickle trust; licence limits; recordings are personal data. Essential. Part 12 §13.5.

## 15.13 Maintenance

- Re-run reports after any model change and refresh the README table. Essential.
- Keep the locked set locked; score once. Essential.
- Keep PR stack merges in order; merge lower changes upward. Essential.
- Update project memory notes when decisions change. Essential.
