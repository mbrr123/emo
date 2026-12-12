# Part 8. Problems, bugs, risks and technical debt

The detailed items answer the eight questions asked for: **What** is wrong, **Impact** (how it affects the system), **Why** it happens, **Where** it originates, **Tried** (what we already did), **Status**, **Fix** (recommended resolution, within the current architecture) and **Fix touches** (what else a fix could affect). Two extra lines, **Evidence** (how we know) and **Workaround** (what to do today), are added where useful. Short items in 9.4 to 9.9 answer the same questions in one or two lines.

Items are split into **verified** (seen in code, a test or a measured report) and **suspected** (a plausible risk nobody has measured). IDs are stable so later threads can refer to them.

Summary:

| ID | Category | Severity for the demo | Verified? |
|---|---|---|---|
| F1 | Functional / AI | High | Verified |
| F2 | Functional / AI | High | Verified |
| F3 | Data reliability | Medium | Verified |
| A1 | AI | High | Verified |
| A2 | AI | Medium | Verified |
| A3 | AI | Medium | Verified |
| A4 | AI / evaluation | Medium | Verified |
| A5 | AI | Low | Verified |
| E1 | Evaluation | Medium | Verified |
| E2 | Evaluation / docs | Medium | Verified |
| E3 | Evaluation | Medium | Verified |
| B1 | Backend | Low | Verified |
| B2 | Backend | Medium (by design) | Verified |
| B3 | Backend | Low | Verified |
| D1 | Deployment | Medium | Verified |
| D2 | Deployment | Medium | Verified |
| D3 | Deployment | Medium | Verified (unknown state) |
| D4 | Deployment | Low | Verified |
| FE1 | Frontend | Low | Verified |
| S1 to S4 | Security | Low (local demo) | Verified |
| L1 | Licensing | Medium (after hackathon) | Verified |
| I1 to I6 | Incomplete work | varies | Verified |
| R1 to R7 | Suspected risks | varies | Not measured |

---

## 9.1 Functional and AI problems (verified)

### F1. Calm openings still often de-escalate
- **What.** In a calm call opening the system is in NORMAL only about a third of the time; the rest is DEESCALATE.
- **Where.** `emote/model.py` (`EmoteTracker`, distress prior), `safety/controller.py` (rule 4, distress ≥ 0.4).
- **Why.** Acted-speech training makes ordinary speech look mildly distressed, and before the baseline is ready (10 s voiced) the model has no personal reference.
- **Impact.** The assistant slows down and empathises with calm callers; looks over-cautious to judges. Not unsafe.
- **Evidence.** `eval/decision_report.md`: "calm intro normal" 33.2% (CI 24.3 to 44.5%) on 40 stitched tuning calls (was 6.9%).
- **Status.** Open; improved by PR #7.
- **Workaround.** Explain in the demo that DEESCALATE is the conservative default while the baseline forms.
- **Tried.** Distress prior shift (0.5 → 0.25), 1.5 s minimum speech before the first estimate, provisional z ignored, calibrator prior shift, HAMILTON lock-in fix (PR #7): normal share 6.9% → 33%.
- **Fix.** LibriSpeech/team-recording recalibration; or (needs MBRR's approval because it is safety-controller tuning) require baseline readiness before rule 4 can fire from early estimates.
- **Fix touches.** Raising thresholds delays real distress detection (continue-while-distressed is 0% today and must stay 0%); safety tests in `test_safety_rules.py`; decision and calm-call reports must be re-run.

### F2. Calm callers sometimes handed off
- **What.** 17% of held-out LibriSpeech calm calls (check half) hand off at least once; 0% on the fit half.
- **Where.** As F1; rule 2 (distress ≥ 0.7 in 3 of 5) and rule 3 (low confidence 15 s).
- **Why.** Domain gap (read audiobook speech vs acted training), small sample.
- **Impact.** A calm real caller could be transferred to a human; costly but safe direction.
- **Evidence.** `eval/calm_calls_report.md`, prior 0.25: fit 0%, check 17%.
- **Status.** Open.
- **Workaround.** Use calm, clear speech in the demo; mic check first.
- **Tried.** Prior chosen on the LibriSpeech fit half (0.25: 0% fit, 17% check; 0.5: 33%).
- **Fix.** Recalibrate on team recordings; check which rule fires (distress vs low confidence) before changing thresholds.
- **Fix touches.** Same trade-off as F1; the prior also shifts every distress number shown on screen.

### F3. Baseline contamination still 48%
- **What.** In distress segments 48% of ticks are compared against a baseline that already absorbed distressed speech.
- **Where.** `audio/baseline.py`.
- **Why.** Distress feedback only arrives once EMOTE is confident and the baseline is ready; early distress enters before guards act.
- **Impact.** z-scores shrink during distress, weakening the evidence features and the baseline-z part of the model.
- **Evidence.** `eval/decision_report.md`: 329/683 (48.2%) vs legacy 48.1%.
- **Status.** Open; "lower the freeze threshold" mentioned as next step in memory, not done.
- **Workaround.** None in place. The primary model also uses wav2vec2 and raw eGeMAPS features, which the baseline does not touch; how much this limits the damage is not measured.
- **Tried.** Commit delay with rollback, distress-feedback freeze, distress release, atypical-speech freeze with guarded re-anchor, provisional z ignored by EMOTE (PRs #4, #7). Contamination unchanged (48.2% vs 48.1%).
- **Fix.** Lower freeze threshold, longer commit delay, or freeze on raw-feature outliers before readiness. Measure with the same contamination metric.
- **Fix touches.** Freezing more makes the baseline ready later (more time before z-features count, more `unready_baseline_factor` confidence discount), which can worsen F1; baseline tests; EMOTE heads trained with offline z.

### A1. Real-speech generalisation is weak
- **What.** Distress AUROC drops from 0.915 (acted CREMA-D) to ~0.72 (RAVDESS) and ~0.63 to 0.66 (MELD TV dialogue).
- **Where.** `emote/train.py`, training data.
- **Why.** Trained on acted emotional speech from one corpus.
- **Impact.** On real callers EMOTE will be much less accurate than the headline number.
- **Evidence.** `eval/emote_report.md`, `eval/emote_benchmark_clean.md`, PR #7 description.
- **Status.** A generalisation retrain was **running on 2026-12-12 night** in the "Apply component decisions to EMOTE" thread; outcome unknown at writing.
- **Workaround.** State the limitation openly (README does).
- **Tried.** Phone-band augmentation, 25% pretrained blend (PR #7); MELD benchmark added.
- **Fix.** The running retrain; recalibrate on team recordings; more real-speech data.
- **Fix touches.** New bundles change every downstream number: prior, calibration, decision report, README table; the laptop needs the new bundles and matching library versions.

### A2. Anger is counted as distress
- **What.** "Agitated" (anger, high fear/disgust) is part of distress.
- **Where.** `emote/labels.py`.
- **Why.** Design choice: both need de-escalation.
- **Impact.** An angry but not vulnerable caller is treated like a distressed one; can mean handoffs that are not about vulnerability.
- **Evidence.** Code; demo plan risk 6.
- **Status.** Open; "consider separating anger" planned.
- **Workaround.** Detail head shows angry vs distressed on screen.
- **Tried.** Nothing beyond the 5-way detail head.
- **Fix.** Separate heads, or a controller rule that treats subdued distress differently. A policy change: MBRR decides.
- **Fix touches.** Label mapping, training, the controller's distress rules and the decision evaluation.

### A3. Forecaster worse than persistence
- **What.** Particle filter AUROC 0.636/0.640/0.633 vs persistence 0.711/0.705/0.725.
- **Where.** `forecast/filter.py`, `config/forecast.yaml`.
- **Why.** Rates are a hand-set prior; emissions fitted on 728 ticks from stitched acted calls whose transitions are artificial.
- **Impact.** Forecast panel is not trustworthy; it still feeds HAMILTON's `forecast_rise` (see E1).
- **Evidence.** `eval/forecast_report.md`.
- **Status.** Accepted; forecaster is advisory by decision.
- **Workaround.** Advisory policy; guard.
- **Tried.** Fitting emissions on calibration actors; comparison vs persistence and EWMA; made advisory and guarded (PR #5).
- **Fix.** Fit rates on real call data when available; or show persistence on screen. Do not let it drive the controller.
- **Fix touches.** HAMILTON's `forecast_rise` feature and the dashboard forecast panel; under `deescalate_only` also the controller.

### A4. Small test sets
- **What.** 18 CREMA-D test speakers; 40 stitched calls; 5 locked demo calls.
- **Impact.** Wide confidence intervals (e.g. calm-intro normal 24 to 45%).
- **Evidence.** Reports print speaker-bootstrap CIs.
- **Status / Fix.** Report CIs (done); locked set gives one clean final number.

### A5. Detail head weak
- **What.** 5-way detail macro-F1 0.575.
- **Impact.** Detail labels on screen are often wrong; not used by any decision.
- **Status.** Accepted; display only. **Fix.** Label it as indicative on screen.

## 9.2 Evaluation problems (verified)

### E1. Decision evaluation does not include the forecaster's effect on HAMILTON
- **What.** HAMILTON reads `state.forecast.p_distress_15s` (`forecast_rise`), so a working forecaster can change the executed action (inside the mask). The decision report replays ticks collected **without** forecasts, and the forecast tests only compare controller modes or broken forecasters.
- **Where.** `hamilton/ranker.py`, `evaluation/decisions.py`, `forecast/compare.py`, `tests/test_failsafe_pipeline.py`.
- **Why.** Collection (`forecast.collect`) records EMOTE output before forecasting.
- **Impact.** Unknown; the live pipeline's action mix may differ from `decision_report.md`. `docs/design.md`'s "decisions bit-identical" claim is true for modes, not for executed actions.
- **Evidence.** Code reading (this audit). Not measured.
- **Status.** Open.
- **Workaround.** None needed for safety (mask still holds).
- **Tried.** Nothing yet; found by this audit.
- **Fix.** Run the decision harness on runner output with and without `--no-forecast` and report both; or set `forecast_rise` weights to 0 if the effect is unwanted.
- **Fix touches.** Possibly the ranker weights (`config/hamilton.yaml`) and the README wording on forecaster isolation.

### E2. Some committed reports are stale
- **What.** `eval/emote_benchmark_clean.md` (MELD 0.631) and `eval/emote_benchmark_telephone.md` (0.931 → 0.881, pre-augmentation model) do not match PR #7's numbers for the shipped model (MELD 0.661, telephone 0.893). README quotes the committed files.
- **Where.** `eval/`, README results table (PR #10).
- **Impact.** A reviewer may see inconsistent numbers.
- **Evidence.** Files vs PR #7 description.
- **Status.** Open.
- **Tried.** Nothing yet.
- **Fix.** Re-run `python -m air.emote.benchmark --channel telephone` and `--channel clean --meld data/raw/meld` with the shipped bundles, commit, refresh README.
- **Fix touches.** README results table (PR #10), `docs/evaluation.md`.

### E3. Locked final test not scored
- **What.** `config/demo_holdout.yaml` is enforced but never scored. **Status.** Planned Day 3, once. **Fix.** Score once after code freeze; never tune afterwards.

## 9.3 Backend / pipeline (verified)

### B1. `MicSource.status_errors` is never consumed
- **Where.** `audio/sources.py`. Comment says it feeds the quality monitor; nothing reads it.
- **Impact.** Mic overflows/underflows are invisible except as audio artefacts.
- **Tried.** Nothing.
- **Fix.** Add to the record or reduce reliability when it increments.
- **Fix touches.** Reliability, therefore rule 1 (10 s low reliability) and confidence.

### B2. Faults are sticky
- **What.** Any exception in the front end or EMOTE hands off for the rest of the call.
- **Why.** Deliberate fail-safe design (PR #2/#6).
- **Impact.** One transient error ends automation for the call. Correct for safety, harsh for a demo.
- **Status.** By design; do not change without MBRR.

### B3. Call time drifts on overrun
- **What.** After an `Overrun` the reader skips to new audio, but call time counts processed samples, so `t` falls behind wall time.
- **Where.** `pipeline/run.py`, `audio/frontend.py`.
- **Impact.** Timeline and script steps shift; only if the laptop falls > 30 s behind.
- **Tried.** Nothing; overrun has not been reported in practice.
- **Fix.** Advance the front end clock by the skipped samples.
- **Fix touches.** Baseline timing and VAD state expect contiguous audio; skipping must reset or account for the gap.

## 9.4 Deployment (verified)

- **D1. `httpx` missing from `requirements-windows.txt`.** The LLM explainer cannot run on the laptop without `pip install httpx`. Fix: add a pin if the LLM is wanted.
- **D2. Full call view not run on the laptop.** Only cloud-tested (Playwright). At 1366×768 the sidebar must be collapsed or zoom 80 to 90%. Fix: run it on the laptop before the demo.
- **D3. Laptop checkout state unknown.** It was installed from the PR #8 branch; whether it has PRs #7, #9, #10 and the phone-augmented bundles is not recorded. Fix: `git -C C:\Users\Dell\emo log -1` and check bundle dates.
- **D4. `praat-parselmouth` installed but unused.** Extra dependency; remove or use.

## 9.5 Frontend (verified)

- **FE1. Uploaded file names are used as given** under `runs/uploads/`. Localhost only, low risk. Fix: sanitise the name.

## 9.6 Security (verified, local-demo context)

- **S1.** UDP control port on 127.0.0.1 is unauthenticated: any local process can send `stop`/`start`. Low risk on a personal laptop.
- **S2.** `joblib.load` of model bundles executes pickled code. Only load bundles from trusted sources (project files, own training).
- **S3.** Streamlit binds to localhost (`--server.address` set by `air.dashboard`); no auth. Do not expose it on a network.
- **S4.** No secrets exist in the repo or config (no API keys are used). Nothing to rotate.

## 9.7 Licensing (verified)

- **L1.** openSMILE (audEERING research licence, non-commercial), the wav2vec2 MSP-dim model (CC BY-NC-SA 4.0), RAVDESS (CC BY-NC-SA 4.0), MELD (GPL-3.0) restrict commercial use. No `LICENSE` file in the repo. Fine for a hackathon; must be resolved before any product use.

## 9.8 Incomplete work (verified)

| ID | Item | State |
|---|---|---|
| I1 | Scripted voice assistant (TTS) using the half-duplex gate | deferred by MBRR until the calm-opening fix; fix landed, MBRR to decide |
| I2 | Team role-play recordings (20 to 30 min) for recalibration | not done as far as the threads show |
| I3 | `ruff format` across the repo | deferred until the stack merges |
| I4 | Logistic forecaster | named, not implemented |
| I5 | Window-length sweep | deferred |
| I6 | MBRR's own live-voice test result | not reported in any thread |

## 9.9 Suspected risks (not measured)

| ID | Risk | Why suspected | How to check |
|---|---|---|---|
| R1 | Laptop mic in a noisy hall lowers reliability → handoff after 10 s | reliability rule; hall noise unknown | mic check on site, `air.dashboard.miccheck` |
| R2 | Live tick p50 ~520 ms with peaks over 1 s could build lag | measured p50 only | watch "display lag" in the status line |
| R3 | Speaker echo of the laptop's own audio into the mic (if a TTS is added) | half-duplex only works if turns are reported | use headphones or the gate |
| R4 | Qwen3 latency on the i5 exceeds 3 s → always template | never measured | `python -m air.hamilton` |
| R5 | Windows Defender / first-run model loading slowness | first start took 10 to 30 s | start once before the demo |
| R6 | MAD-based z-scores unstable for very monotone speakers | scale floors exist, untested on real speakers | team recordings |
| R7 | Distress prior 0.25 tuned on LibriSpeech may not suit phone audio | chosen on one corpus | team recordings |
