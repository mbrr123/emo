# Part 5. AI and intelligence system

## 6.0 What is "AI" here and what is deterministic code

| Job | Learned model? | Deterministic code? | Where |
|---|---|---|---|
| Is someone speaking? | Silero VAD (pretrained neural net, local) | hysteresis, hangover, min speech | `audio/vad.py` |
| Acoustic features | none | openSMILE eGeMAPSv02 (DSP), own stats, speech rate, quality | `audio/features.py`, `speech_rate.py`, `quality.py` |
| Personal baseline | none | median/MAD, freeze rules | `audio/baseline.py` |
| Arousal / dominance / valence + embedding | audEERING wav2vec2 (pretrained, local ONNX) | normalisation, rescale | `emote/encoder.py` |
| State, distress, detail, confidence | LightGBM heads + isotonic / Platt / logistic calibrators (trained by us) | prior shift, smoothing, abstention | `emote/model.py` |
| Distress forecast | particle filter whose emission parameters are fitted on data; transition rates are a hand-set prior | all of it is code | `forecast/filter.py` |
| Safety mode (NORMAL / DEESCALATE / HANDOFF) | **none** | rule cascade | `safety/controller.py` |
| Agent action | **none** (hand-set linear weights) | ranking inside the mask, `enforce()` | `hamilton/ranker.py` |
| Supervisor explanation text | local LLM (Qwen3 via Ollama or llama.cpp), **optional and off by default in the pipeline** | template text always ready first | `hamilton/explain.py`, `llm.py` |

The **decision that affects the borrower is always made by deterministic code**: the controller picks the mode and the allowed set, HAMILTON's hand-set linear scores pick an action inside it, and `enforce()` clamps the result. Learned models only produce *measurements* (VAD probability, A/D/V, state probabilities, distress probability, confidence). The LLM writes words for a human and cannot change any decision.

Everything runs **locally**. There are **no cloud AI APIs, no API keys and no per-call costs**. The only network use is downloading models and datasets once (Part 10).

## 6.1 Models in use

| Model | Type | Size | Runtime | Input | Output | Trained by | Status |
|---|---|---|---|---|---|---|---|
| Silero VAD v6 (`silero-vad 6.3`) | small neural VAD | ~2 MB | torch (CPU) | 512 samples @16 kHz | speech prob | Silero team | in use |
| `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` | wav2vec2-large, 12 layers, fine-tuned on MSP-Podcast for A/D/V | ONNX ~610 MB (Zenodo record 6221127) | onnxruntime CPU | 3 s, 16 kHz, normalised | A, D, V in 0..1 (rescaled to −1..1), 1024-d pooled hidden state | audEERING | in use (primary backend) |
| `emote_w2v2.joblib` (variant `w2v2+egemaps+bz+w2v2delta`) | LightGBM state head (3 classes), detail head (5), distress head, calibrators, PCA 64 + delta PCA 64 | small | lightgbm / sklearn | ~eGeMAPS window stats + baseline z + PCA embedding + deltas | probabilities | us, `air.emote.train` | shipped (phone-band augmented + 25% pretrained blend) |
| `emote_egemaps.joblib` (variant `egemaps+bz`) | same heads without w2v2 | small | lightgbm / sklearn | eGeMAPS + baseline z | probabilities + A/V regressors | us | shipped fallback (`--egemaps-only`, or encoder missing) |
| Particle filter | probabilistic state-space model | config only | NumPy | logit distress, arousal | p(distress) at 5/15/30 s, bands, regimes | emissions fitted by `air.forecast.fit` | in use, advisory |
| Qwen3 4B (or 1.7B) | local LLM | ~2.5 GB (4B Q4, not in repo) | Ollama or llama.cpp server | JSON context, no identifiers | JSON {explanation, suggested_line} | Alibaba Qwen | **code exists, never run in this project** (no Ollama in the cloud container; not installed on the laptop as far as any thread reports) |

## 6.2 Personal baseline algorithm (`AdaptiveBaseline`)

- Per call, for each tracked key (six gauges and every window statistic), keep a deque of up to 60 committed tick values.
- `z = clip((x − median) / max(1.4826·MAD, floor), ±6)`. Scale floors per gauge stop tiny MADs blowing up z.
- **Ready** after 10 s of voiced speech committed; **provisional** z after 3 ticks (EMOTE ignores provisional z: it NaNs baseline columns until `baseline_ready`).
- **Freeze reasons** (tick not added): silence, bad audio (reliability below threshold), `distress_feedback ≥ 0.5` from EMOTE, 3-tick release after distress, `atypical_speech` (≥ 2 gauges with |z| ≥ 2.5 once ready; after 20 consecutive atypical ticks re-anchor, but only if max distress so far < 0.3), no gauges.
- **Commit delay** of 3 ticks: new values wait in a pending queue; if distress feedback arrives within the delay they are rolled back. This stops the first second of an outburst entering the baseline.
- **Known limit (measured).** 48% of ticks in distress segments still find a contaminated baseline on the 40 tuning calls (decision report: 329/683), essentially unchanged from the legacy baseline (48.1%). The fix is open.

## 6.3 EMOTE models in detail

**Training data and labels** (`emote/labels.py`, `train.py`):

- CREMA-D (91 actors, 6 emotions, intensity levels), split by actor with seed 0 into train 51, calibration 14, test 18 after removing the 8 locked actors from train. RAVDESS (24 actors) used only for cross-corpus testing; actors 19 to 24 locked.
- Mapping to the three internal classes: anger → agitated; fear high intensity → agitated, other fear → subdued; disgust high → agitated, other disgust excluded; sad → subdued; neutral, happy, calm → calm. Distress = agitated ∪ subdued.
- Detail head: calm / stressed / angry / distressed / resigned.
- Sample weight `0.4 + 0.6 × listener agreement` (CREMA-D perceptual ratings).
- 15% of training rows have their baseline columns blanked (`EARLY_CALL_FRACTION`) so the model works before the baseline is ready.
- `--augment <dir>` adds phone-band copies (8 kHz resample, 300 to 3400 Hz band-pass, mu-law) of training clips. The shipped primary bundle was trained with it.

**Variants trained** (five; two shipped): eGeMAPS only, eGeMAPS + baseline z (shipped fallback), w2v2 only, w2v2 + eGeMAPS + baseline z, w2v2 + eGeMAPS + bz + w2v2 deltas (shipped primary).

**Heads**

1. State head: LightGBM multiclass on 3 classes, then temperature scaling fitted on calibration actors.
2. Distress head: LightGBM binary → isotonic regression on calibration actors. For the primary bundle the result is blended with a zero-shot logistic on the pretrained A/D/V (3 weights, Platt-calibrated): 75% own head, 25% pretrained, in standardised log-odds. The blend was chosen to keep some of the pretrained model's real-speech generalisation.
3. Confidence: isotonic map from top-class probability to P(top class correct) on calibration actors.
4. Detail head: LightGBM on 5 classes.
5. eGeMAPS bundle only: LightGBM regressors for arousal and valence.

**Inference-time logic** (`EmoteTracker`, config in `TrackerConfig`): see Part 4, Stage 3. Key constants: abstain below confidence 0.4; need voiced ratio ≥ 0.15; first estimate needs 1.5 s of speech; prior shift to 0.25 base rate; EMA 0.5; decay 0.97/s in silence.

**Measured quality** (from `eval/emote_report.md`, `decision_report.md`, `calm_calls_report.md`, all on acted or stitched data unless noted):

| Metric | Value |
|---|---|
| CREMA-D test (18 actors) distress AUROC, shipped primary | 0.915 (CI 0.89 to 0.93) |
| quiet-distress AUROC / agitated AUROC | 0.935 / 0.897 |
| state macro-F1 / ECE | 0.756 / 0.032 |
| RAVDESS cross-corpus distress AUROC | 0.724 |
| eGeMAPS-only / shipped fallback | 0.800 / 0.832 |
| zero-shot pretrained A/D/V logistic | 0.693 CREMA-D, 0.775 RAVDESS |
| detail head macro-F1 | 0.575 |
| MELD (real TV dialogue) distress AUROC | 0.631 in `eval/emote_benchmark_clean.md`; PR #7 body reports 0.661 for the shipped model (the report file was not refreshed, see Part 8) |
| telephone channel | 0.931 → 0.881 in the committed report (pre-augmentation model); PR #7 reports 0.893 for the shipped model |
| 40 stitched tuning calls, EMOTE tick AUROC | 0.936 |
| VAD misses on subdued-distress clips | 1.0% |

## 6.4 Forecaster (`ParticleForecaster`)

- **State.** 1,000 particles, each with a discrete regime state in {calm, agitated, subdued}, a per-caller offset `b`, an AR(1) residual (φ = 0.7905) and a Gamma(shape 2) rate multiplier (individual volatility).
- **Transition.** Continuous-time Markov chain with a generator matrix Q (rates from `config/forecast.yaml`); the transition matrix for `dt` uses a second-order expansion of `expm(Q·dt·m)`.
- **Observation.** y = (logit of EMOTE distress, arousal), Gaussian emissions per state, means and covariances fitted by `air.forecast.fit` on 728 ticks from 13 calibration actors.
- **Update.** Weight by likelihood (skipped when reliability < 0.3), normalise, systematic resampling when ESS < 50%.
- **Forecast.** For each horizon, probability of being in a distress state at t+h, using closed-form leave-calm probability per particle; 10th to 90th percentile band; regime probabilities stable / escalating / withdrawing.
- **Measured.** On the 40 tuning calls the particle filter is **worse than simple persistence** (AUROC 0.636/0.640/0.633 vs 0.711/0.705/0.725 at 5/15/30 s). It is therefore advisory: off the controller's rules by default (`forecast_policy: advisory`), shown on screen, and read by HAMILTON's `forecast_rise` feature.
- **Not implemented:** the "logistic" method named in `Forecast.method`, and any special handling of rare trajectories.

## 6.5 Safety controller (no AI)

Rules, thresholds, hysteresis and latch are listed in Part 4 Stage 5. Design property: the controller never imports a model, never waits on one, and never raises. It is the only component allowed to choose the mode. Property tests with Hypothesis check invariants such as "the executed action is always inside the mask", "handoff latches", "NORMAL only when input is fresh, valid and below the de-escalate threshold" and "stale input always hands off" (`tests/test_safety_properties.py`).

## 6.6 HAMILTON (no learned model)

- Linear score per allowed action with the weights in `config/hamilton.yaml` (biases, distress, forecast rise, recency, uncertainty, trend, sustained, script-step bonuses). Weights are hand-set, **not learned**; there is no training data for actions.
- Decision-quality evaluation compares "oracle state" (labels) vs "EMOTE state" inputs and ranker v1 vs v2 (`eval/decision_report.md`).
- Missing state is treated pessimistically (distress 1.0, full uncertainty).

## 6.7 The LLM explainer

- **When called.** Only when the mode changes, and only if a backend is configured *and* the pipeline was started with `--llm`. The dashboard does **not** pass `--llm`, so in the demo every explanation is the template. `python -m air.hamilton` is a one-shot smoke test of the configured backend.
- **Backends.** `ollama` → `POST {base_url}/api/chat` with `think: false` and `format` = JSON schema; `llamacpp` → `POST {base_url}/v1/chat/completions` with `response_format` json_schema. Model `qwen3:4b` (or `qwen3:1.7b`), temperature 0.2, max 160 tokens, timeout 3 s. Uses `httpx` (not in the Windows pins).
- **Prompt.** A fixed system prompt (in `explain.py`) says the system hears only acoustic features against the caller's own baseline, never words; the action is already chosen and must not be questioned; reply as JSON with `explanation` (two short sentences: why, and which vocal signals) and `suggested_line`. The user message is `/no_think` + a JSON context: mode, rule, executed action, top-3 evidence z-scores, distress, confidence, forecast, script step. No call id, no names, no numbers about the debt.
- **Validation.** JSON parse; length ≤ 600 / 250 chars; banned phrases (legal action, must pay, immediately, final notice, court, police, consequences) → reject; first two sentences kept; a reply for an older mode change is discarded.
- **Fallback.** The template (`fallback_lines` per action plus a rule-based explanation) is returned at once and kept on timeout, error, rejection or no backend.
- **Cost / limits.** Zero API cost. Since PR #12 the dashboard passes `--llm`, but with the agent on the explainer stays on templates (see 6.7b).

## 6.7b The Qwen3 agents (added 12-13 Dec, PR #12)

Full description: [docs/agents.md](../agents.md). Summary for maintainers:

- **HAMILTON agent** (`air.hamilton.agentic.HamiltonAgent`): triggered on a mode change, a stable EMOTE state change (3 readings, `min_interval_s` apart) or the script reaching payment discussion / negotiation. Qwen3 calls tools in `air.hamilton.tools` (EMOTE history, forecast, actions tried, MOCK account, MOCK policy) through Ollama's native tool calling, then returns JSON {action, script_line, offer_plan_id, rationale}. Max 3 tool rounds, 60 s budget, streamed so a timeout or cancel drops the connection.
- **Validation** (`validate_proposal`, every tick): same mode as requested, younger than 45 s, in the mask, never less careful than the ranker's choice on that tick (exception: offer restructuring may replace slow down), offers need an eligible plan and confidence ≥ 0.5. Then `enforce()`. Tested exhaustively and with random model output.
- **Briefing agent** (`HandoffBriefer`): on handoff, cancels the decision agent and writes {trajectory, tried, offer}; deterministic `template_brief` shown first and kept on any failure.
- **Explainer** stays in the code; with the agent on it runs on templates only (one local model).
- **Trace**: `AgentTrace` events drained into each tick record as `agent_events`; dashboard "Agent trace" panel.
- **Latency**: Qwen3-4B on 4 cloud vCPUs 25-35 s per agent decision idle, 40-60 s with EMOTE running; brief 10-45 s. Laptop numbers: run `python -m air.hamilton.agentbench`.

## 6.8 Conflict resolution between components

| Conflict | Resolution |
|---|---|
| EMOTE says calm, forecast says rising | Controller ignores the forecast (advisory); HAMILTON's `forecast_rise` can push towards slow-down within the mask |
| HAMILTON prefers continue, controller says DEESCALATE | `continue` is not in the mask, so it is never scored |
| LLM explanation text suggests another action | Text cannot change `executed`; banned phrases rejected |
| Qwen3 agent proposes an action | used only if `validate_proposal` accepts it on the current tick (never less careful than the ranker), then `enforce()` |
| EMOTE uncertain | state `uncertain`, distress held; after 15 s of low confidence with a ready baseline → HANDOFF |
| Model crash | sticky fault → HANDOFF |
| Baseline vs distress | distress feedback freezes the baseline |

## 6.9 Confidence and validation summary

- Every `EmoteState` passes pydantic validation at construction and again in the controller (`validate_state`).
- Confidence is calibrated (isotonic) and then discounted for little speech, poor reliability, unready baseline and fallback backend.
- Forecast outputs are range-checked by the guard.
- The locked final-test set (`config/demo_holdout.yaml`) is enforced in training (`holdout.assert_clean`) but **has not been scored yet**.
