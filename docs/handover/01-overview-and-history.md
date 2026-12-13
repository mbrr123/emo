# Part 1. Project overview, vision and history

## 1. Project overview and vision

### 1.1 What the project is

**AIR Assistance** ("Acoustically Intelligent and Responsible Assistant") is a real-time co-pilot for automated debt-collection calls. It listens to the borrower's voice, never to the words, and once a second it:

1. estimates the borrower's emotional state from acoustics alone (agent **EMOTE**);
2. optionally forecasts the chance the borrower will be distressed 5, 15 and 30 seconds from now (the **forecaster**, a Sequential Monte Carlo particle filter);
3. decides, with a deterministic rule machine (the **safety controller**), which actions the collection agent is still allowed to take;
4. picks the best of the allowed actions (agent **HAMILTON**), and asks a local LLM (Qwen3) to describe the decision for a human supervisor, off the critical path.

The four actions are *Continue*, *Slow down and empathise*, *Offer restructuring* and *Human handoff*.

It is a hackathon entry by team ThatGPT for the Perfios x Techfest IIT Bombay "Agentic AI in BFSI" hackathon, domain debt collections, problem statement "Paralinguistic State Detection from Voice, Not Transcript".

### 1.2 The problem and why it exists

Lenders increasingly run first-line collection calls through automated voice agents. Those agents follow a script: identify, remind, ask for payment, negotiate. They do not notice when the person on the line is angry, panicking or breaking down, so they keep applying pressure. That harms vulnerable borrowers, produces complaints, and creates regulatory exposure under fair-practice rules for recovery agents. Human agents notice tone; scripted bots do not.

The brief adds a hard constraint: detect state from **paralinguistics** (how something is said), not from a transcript. The project adopted that as a design principle rather than only a rule (see Part 2, "Voice only"):

- *Privacy*: what a borrower says about money, health or family is the most sensitive content of the call. A system that never produces words cannot leak or log them.
- *Language independence*: Indian collection calls code-switch between English, Hindi and regional languages. Prosody carries distress across languages; ASR would need a model per language.
- *Latency*: acoustic features are ready every second on a laptop CPU.

### 1.3 Intended users

| User | What they get |
|---|---|
| The automated collection agent (the "speaking assistant") | An *executed action* every second that it must obey: keep going, soften, offer a plan, or stop and hand over. |
| The human supervisor / human agent receiving a handoff | A dashboard with the caller's state, the rule that fired, the acoustic evidence and a two-sentence explanation plus a suggested empathetic line. |
| Compliance / audit | A per-second record of every decision, the rule that produced it, the triggering values, and no words or audio. |
| The lender (Perfios-type customer) | Fewer pressured vulnerable borrowers, an auditable safety story, and a system that runs on premises. |
| Hackathon judges | A live demo and a repository that will also be reviewed by an AI code reviewer. |

### 1.4 The proposed solution, in one picture

```mermaid
flowchart LR
    V["Borrower voice"] --> F["Front end:<br/>VAD, eGeMAPS, speech rate,<br/>quality, personal baseline"]
    F --> E["EMOTE:<br/>state, distress probability,<br/>confidence, arousal/valence"]
    E --> P["Forecaster (advisory):<br/>P(distress) at 5/15/30 s"]
    P --> S["Safety controller:<br/>mode + allowed actions"]
    S --> H["HAMILTON:<br/>rank inside the mask"]
    H --> X["enforce(): executed action"]
    X --> A["Speaking assistant / human"]
    H -.->|"async, on mode change"| L["Local Qwen3:<br/>explanation text only"]
```

### 1.5 What we are ultimately trying to build

The intended final product is a component a lender plugs between its voice bot and the telephony stream. It hears the borrower channel, outputs an allowed-action mask and a recommended action every second, hands off to a human when the borrower is distressed or the system is unsure or broken, and logs an auditable trail. In the demo it appears as a Streamlit dashboard on a Windows laptop: a live microphone (or a replayed recording) on the left, four panels (EMOTE state, forecast, safety gate, HAMILTON action) and a whole-call timeline.

What the final product should behave like, in priority order:

1. **Never keep pushing a distressed borrower.** The measured "continue while distressed" rate on stitched calls is 0%.
2. **Fail safe.** Anything broken, stale or unreadable ends in human handoff within 3 s.
3. **Not cry wolf too often.** Calm callers should mostly stay in normal mode. This is the weakest property today (see Part 8).
4. **Explain itself** with acoustic evidence, never words.
5. **Run locally** on a laptop CPU, one tick per second.

### 1.6 What makes the approach different

- **Per-caller baseline.** Every acoustic feature is also expressed as a z-score against this caller's own robust baseline (median/MAD), learned in the first seconds and frozen during silence, bad audio and suspected distress. A naturally loud speaker is not "agitated".
- **Deterministic safety gate between ML and the borrower.** Models estimate; a small, property-tested state machine decides what is allowed; `enforce()` makes it impossible for the ranker (or a bug) to widen the allowed set.
- **LLM strictly off the hot path.** Qwen3 writes captions after the fact, with a 3 s timeout and a template fallback. It never chooses an action.
- **Forecasting as an explicit, isolated, measured component.** The original pitch made Monte Carlo forecasting the core innovation. It is built, but measured honestly: it loses to a persistence baseline on AUROC, so it is advisory and cannot change a decision (proved by a with/without/crashing comparison).
- **Honest evaluation.** Speaker-independent splits everywhere, speaker-level bootstrap intervals, a locked final-test set, separate reports for detection, forecasting and decision quality, and an "oracle perception" replay that separates policy errors from perception errors.

### 1.7 Core objectives

1. Detect current distress (including *quiet* distress: subdued, resigned, not loud) from voice alone.
2. Keep collection pressure off distressed callers, deterministically and auditably.
3. Hand off to a human on distress, sustained uncertainty or any system failure.
4. Forecast risk, but only let it matter once it is shown to help.
5. Demonstrate all of it live, honestly, within the hackathon window.

### 1.8 Long-term ambitions (stated in the original plan or README, not built)

- Hindi, Tamil and other languages (deferred from the original abstract).
- Commitment-credibility scoring and collection-agent conduct monitoring (in the original abstract; explicitly deferred).
- Validation on consented real collection calls with a lender's compliance team.
- Learning forecaster transition rates from real calls; action-conditioned forecasting ("what happens if we offer restructuring now?").
- Replacing non-commercial components (openSMILE, the audEERING model) before production.

### 1.9 How the idea evolved

| Stage | Original idea (MBRR's context doc, 7 Dec) | What it became | Why |
|---|---|---|---|
| Core innovation | Monte Carlo trajectory forecasting from a synthetic Monte Carlo dataset | A particle filter whose observation model is fitted on real EMOTE output and whose transition rates are a stated prior; advisory only | The synthetic dataset was judged fictional by MBRR on 10 Dec, and no available corpus records second-by-second state change in real calls. Measured AUROC is below persistence. |
| Emotion model | LightGBM trained on emotion corpora from eGeMAPS | Pretrained audEERING wav2vec2 (MSP-Podcast dimensional model) plus our LightGBM heads on its embedding, eGeMAPS and baseline z-scores; eGeMAPS-only bundle kept as fallback | Valence from eGeMAPS alone is weak; the pretrained model was trained on natural podcast speech. Measured: eGeMAPS-only 0.80 AUROC vs combined 0.915 on CREMA-D test. |
| States | 7 states: calm, stressed, angry, evasive, distressed, resigned, cooperative | 4 public states (calm, agitated, subdued distress, uncertain) plus a 5-way internal estimate (calm, stressed, angry, distressed, resigned); evasive and cooperative marked unsupported | Evasive and cooperative depend on content, not sound. MBRR's 12 Dec decision: "modify, keep richer internal estimates". |
| HAMILTON | Quantized Qwen3-4B makes the decision, within the safety mask | Deterministic linear ranker decides; Qwen3 only explains, asynchronously | LLM latency and failure modes must not delay protection; an LLM caption is testable and not prompt-injectable into actions. |
| Timeline | 3 days | 5 to 6 days (corrected 7 Dec), then "3 days left" from 12 Dec | MBRR corrections. |
| Demo | Scripted TTS voice assistant + dashboard | Live-mic EMOTE screen and full-call dashboard on MBRR's Windows laptop; scripted voice assistant deferred | Time; MBRR chose to wait for the calm-opening fix before deciding on the assistant. |
| Validation | Team recordings | Public corpora: CREMA-D, RAVDESS, MELD, LibriSpeech, plus stitched calls and a locked test set | MBRR asked whether data could be had without role-play; public sets were used instead, and role-play remains the recommended next step. |

---

## 2. Everything done so far

All times are UTC unless marked IST (UTC+5:30). Commit hashes are on the PR stack.

### 2.1 Timeline

```mermaid
timeline
    title AIR Assistance, 7 to 12 December 2026
    7 Dec : Context doc posted (13:34) : Plan review and 6-day plan agreed (14:18) : Skeleton and data contract on main (6d9c9fc) : PR #2 safety controller merged : PR #1 audio front end merged : PR #3 HAMILTON opened : PR #4 EMOTE built overnight
    8 Dec : EMOTE results (AUROC 0.925 CREMA-D, 0.73 RAVDESS) : VAD misses 23% of quiet distress reported
    9 Dec : Full-product summary and "is it winnable" review
    10 Dec : MBRR: synthetic Monte Carlo data is fictional : Decision: forecaster becomes an isolated, advisory fallback : PR #5 forecaster
    11 Dec : Forecaster results: no decision changes, loses to persistence : Calm-opening false handoff identified
    12 Dec : Component decisions, "3 days left", "accuracy first" : PR #6 runner, PR #7 accuracy fixes, locked test set : PR #8 live screen installed on Windows laptop : PR #9 full call dashboard : Distress prior 0.25, false early handoffs 60% to 0% : PR #10 repo polish : Generalisation retrain started (in progress)
```

### 2.2 Stage by stage

#### Stage 0. Context and plan review (7 Dec, 13:34 to 14:20)

- **Wanted.** MBRR posted the full context: EMOTE + HAMILTON, Monte Carlo forecasting as the core innovation, a "generated" synthetic Monte Carlo dataset, openSMILE eGeMAPS, LightGBM, quantized Qwen3-4B, Streamlit + Plotly, Parquet, pytest, 25-milestone checklist, 3-day plan.
- **Considered.** A review produced a recommended-changes document (artifact "AIR Assistance: recommended changes and 6-day plan") with eight changes: shared data contract first; pretrained wav2vec2 for arousal/valence with LightGBM heads; 4 states instead of 7; particle filter with the synthetic data used only for priors; stitched-call evaluation against persistence/EWMA/logistic baselines; deterministic controller (rules 1 to 5) with hysteresis and handoff latch; Qwen only for async explanations; a demo of prepared recordings plus a rehearsed live segment and a "kill EMOTE, watch the handoff" finale.
- **Decided.** MBRR corrected the timeline to 5 to 6 days and asked for technical detail ("bro use needed technical aspect im not that dumb"); then "ok agreed" (14:18). The licence concern was raised then: openSMILE and the audEERING model are research / non-commercial.
- **Not done from that plan.** Team size was never answered (plan assumed four). The synthetic dataset was never pushed to the repo.

#### Stage 1. Repo skeleton and shared contract (7 Dec, 14:23)

- **Implemented.** Commit `6d9c9fc` on `main`: `pyproject.toml`, `src/air/contracts.py` (pydantic models `Observation`, `EmoteState`, `Forecast`, `Action`, `Mode`, `ActionMask`, `SafetyDecision`, `enforce()`), `src/air/fakes.py` (fake streams so modules could be built in parallel), `tests/test_contracts.py`, `tests/test_no_transcripts.py`.
- **Why.** So that the audio, EMOTE, forecast, safety and HAMILTON workstreams could be built at the same time against fake data, and so that one file defines everything crossing a module boundary.
- **Side issue.** GitHub made a work branch the default; MBRR switched the default to `main` on request.

#### Stage 2. Safety controller, PR #2 (merged 7 Dec ~15:30)

- **Implemented.** `src/air/safety/` (controller, watchdog loop, config) and `config/safety.yaml`: four rules plus normal, immediate escalation, 10 s exit dwell, handoff latch, never raises. Hypothesis property tests and fault-injection tests.
- **Decision changed.** Staleness threshold set to **2.5 s** instead of the planned 3 s, so that with a 0.25 s watchdog tick the fault-to-handoff time is guaranteed at or under 3 s.
- **Unfinished then.** The "10,000-case" property run was not run at merge time; it exists as `HYPOTHESIS_PROFILE=thorough` (about 15 minutes). There is no record that it has been run since.

#### Stage 3. Audio front end, PR #1 (merged 7 Dec ~15:32)

- **Implemented.** `src/air/audio/`: ring buffer, file and mic sources, Silero VAD with an energy fallback, incremental openSMILE eGeMAPSv02 LLDs aggregated over a 5 s window every 1 s, de Jong-Wempe syllable-nuclei speech rate, quality flags and `audio_reliability`, and the adaptive baseline.
- **Technical choices.** openSMILE functionals were *not* used because they cannot be restricted to VAD speech frames and would recompute the whole window every second; instead each 1 s hop is processed with 0.5 s of left context and the window statistics are computed in Python. Silero rejects synthetic vowels, so synthetic tests use the energy VAD.
- **Integration contract set then.** EMOTE must call `FrontEnd.set_distress_feedback()` each tick; an assistant must call `mark_agent_turn_end()` for response latency; atypical-speech freezes are capped at 20 ticks (re-anchor for the nervous-then-settles case) while EMOTE's distress feedback can freeze indefinitely.
- **Measured then.** p95 per-tick ~86 ms with Silero in the cloud container. Live mic and real speech were not yet verified.

#### Stage 4. HAMILTON, PR #3 (opened 7 Dec 15:37, open)

- **Implemented.** Pure linear ranker over the mask with weights in `config/hamilton.yaml`; `Hamilton.step()` that always goes through `enforce()`; `Explainer` that returns a template immediately and asks Qwen3 (Ollama or llama.cpp) in a background thread on mode change, with a 3 s timeout, a JSON schema, banned-phrase filtering and stale-reply discard; `python -m air.hamilton` smoke test.
- **Unverified.** Qwen3 has never been called for real in any recorded run. Runner and dashboard run with `llm=False` by default, so the dashboard shows template explanations.

#### Stage 5. EMOTE, PR #4 (built 7 to 8 Dec, open)

- **Implemented.** `src/air/emote/`: ONNX wav2vec2 encoder, offline feature extraction through the real `FrontEnd`, label mapping, LightGBM heads (state, distress, confidence), five trained variants, report generator, streaming evaluation on stitched calls, worker CLI.
- **Problems hit.** Hugging Face weights were blocked by the cloud network (the xet CDN), so the model comes from audEERING's official ONNX export on Zenodo (record 6221127). `download.pytorch.org` was blocked in that environment; plain PyPI torch worked.
- **Measured then.** CREMA-D test distress AUROC 0.925, RAVDESS 0.729, stitched-call per-second AUROC 0.906, p95 376 ms per tick on 4 cores. Arousal/valence CCC weak (0.30/0.24 on CREMA-D for the raw pretrained output).
- **Problem found.** Silero VAD heard 23% of sad / low-intensity fear clips as silence, cutting end-to-end quiet-distress recall. On 12 Dec a check found Silero itself misses only ~0.4% of those clips at thresholds 0.15 to 0.5, and the current report shows VAD miss rates of 1.0% for subdued distress. The exact code change that closed the gap is not described in the notes I read; treat "VAD drops quiet distress" as **resolved per the current report**, mechanism to confirm in the commit history of PR #7.

#### Stage 6. Forecaster, PR #5 (10 to 11 Dec, open)

- **Wanted.** The original core innovation: Monte Carlo trajectories, rare-path handling, 5/15/30 s forecasts, comparison against simple baselines.
- **Changed.** On 10 Dec MBRR said the synthetic dataset was fictional and unreliable, then decided: *keep Monte Carlo as a fallback and make sure it does not affect AIR's accuracy*. The synthetic dataset was never pushed and is not used anywhere.
- **Implemented.** `src/air/forecast/`: particle filter over 3 hidden states with per-caller offset, AR(1) residual and per-call rate multiplier; persistence and EWMA baselines; `GuardedForecaster` isolation wrapper; `collect`/`fit`/`compare` scripts; controller option `forecast_policy` (default `advisory`, opt-in `deescalate_only`).
- **Measured.** On 40 held-out stitched calls, decisions were identical with the forecaster off, advisory or crashing every tick. Forecast AUROC 0.64 vs persistence 0.71 at 15 s; better Brier at 15/30 s.
- **Not built.** Logistic-regression forecast baseline (named in the plan and in `Forecast.method`), rare high-risk trajectory sampling, action-conditioned forecasting, a trajectory-pruning visual.
- **Found.** In the calm intro before the baseline is ready, the controller was out of normal mode 94% of the time and handed off on 33% of calls.

#### Stage 7. Component decisions and accuracy fixes, PR #7 (12 Dec, open)

- **MBRR's decisions (12 Dec 08:52).** 4 categories: modify, keep richer internal estimates. Pretrained model: keep but benchmark. eGeMAPS: keep. Six acoustic indicators: restore explicitly. Adaptive baseline: improve, prevent contamination. 5 s windows: test alternatives. Synthetic/acted data: testing only. Stitched recordings: stress tests only. HAMILTON ranker: keep, add temporal context and confidence inputs. Safety controller: keep. LLM off hot path: keep. Evaluation: test forecasting and decision quality separately. Then: "only 3 days left" and "first priority is accuracy".
- **Implemented.**
  - `EmoteState.indicators` (six indicators with value and baseline z, plus silence run and response latency) and `EmoteState.detail` (5-way head, dominance, separate agitated/subdued scores; evasive/cooperative listed as unsupported). Contract bumped to `0.2.0`.
  - Baseline contamination guards: delayed commit with rollback (3 ticks), distress release delay (3 ticks), guarded re-anchor (only if EMOTE stayed below 0.3), and a freeze signal that also uses the state head.
  - EMOTE ignores baseline-relative inputs until `baseline_ready` (root cause of calm-opening false alarms: provisional z-scores from 3 overlapping windows had tiny spread and saturated at the ±6 clip, values never seen in training).
  - Bayes prior shift of the calibrated distress probability from the training base rate (~65% distress in the acted corpora) to `distress_prior` (first 0.5, finally **0.25**, chosen on half of 24 LibriSpeech speakers, checked on the other half and on 40 stitched calls).
  - No first estimate before 1.5 s of speech (a fraction of a second of speech after silence had produced distress 1.0).
  - HAMILTON: trend, sustained-distress and uncertainty inputs; bug fix for "recency lock-in" (recency was re-stamped every slow-down tick, so HAMILTON never returned to Continue).
  - Phone-band augmentation retrain and a 25% blend with a pretrained-only logistic score (chosen on RAVDESS + MELD test, not the locked set).
  - Decision-quality harness with oracle vs EMOTE perception, ranker v1 vs v2, speaker-level CIs and a "before" row; MELD loader (transcript column dropped on load); LibriSpeech false-alarm evaluation; telephone-channel benchmark.
  - Locked final-test set (`config/demo_holdout.yaml`, `air.holdout`) and 5 locked demo calls.
- **Measured result.** On 40 stitched calls: calls handed off before any distress 60% → **0%**; continue-while-distressed stays **0%**; calm intro in normal mode 6.9% → **33.2%**. LibriSpeech neutral calls handed off: 33% at prior 0.5 → 0% (fit half) / 17% (check half) at 0.25.
- **Discarded.** Rescaling the pretrained arousal/valence onto acted circumplex targets: it raised CCC on CREMA-D but lowered RAVDESS arousal CCC, so it is computed for the report only and not shipped.
- **Deferred.** Window-length sweep (3/5/8 s); separating anger from distress in the safety rule.

#### Stage 8. End-to-end runner, PR #6 (12 Dec, open)

- **Implemented.** `src/air/pipeline/`: `CallPipeline` (one tick through every stage), half-duplex gate (comfort noise during assistant speech + 0.3 s), file/folder/mic runners, UDP control port, per-tick JSONL and Parquet records, summaries, a stitched demo-call builder.
- **Why first.** MBRR asked which to build first; the runner was recommended because accuracy measurement on whole calls and the dashboard both depend on it.
- **Measured.** ~4x real time replay, tick p95 ~300 ms; with the gate, 0/20 assistant-turn ticks reached EMOTE as speech (20/20 without), and 0 vs 8 baseline commits of assistant voice. First real run: all 4 test calls falsely handed off in the calm opening (fixed by Stage 7).

#### Stage 9. Live screen and Windows laptop, PR #8 (12 Dec, open)

- **Wanted.** MBRR: "can we demo the emotion detector alone using my live voice tmrw".
- **Implemented.** Streamlit live screen that runs `python -m air.pipeline --mic` as a child process and tails its JSONL; mic check; self-test; `setup_windows.bat` → `scripts/windows/setup.ps1` with pinned `requirements-windows.txt`; `run_demo.bat`; `docs/live_demo.md`.
- **Installed** on MBRR's laptop (Windows x64, i5-1145G7, Python 3.12.10) at `C:\Users\Dell\emo` via Remote Control; setup ~27 min; live tick p50 ~520 ms with wav2vec2. Updated with the retrained bundles at 15:01 UTC and the self-test passed. **MBRR's own live-voice test has not been reported yet.**
- **Security fix.** Dashboard bound to `localhost` only (`1da81ff`).

#### Stage 10. Full call dashboard, PR #9 (12 Dec, open)

- **Implemented.** `src/air/dashboard/call_view.py`: four panels (EMOTE, forecast with bands and most likely regime, safety gate with rule/reason/allowed chips/watchdog, HAMILTON action/explanation/suggested line/scores) and a timeline with state/gate/action lanes; "Open a finished run" mode that needs no models.
- **Tested** in the cloud only (Playwright, real wav2vec2 replay ~200 ms tick). Not yet run on the laptop.

#### Stage 11. Repo polish for AI review, PR #10 (12 Dec, open)

- **Wanted.** MBRR: make the repo look flawless to an AI reviewer. Agreed approach: make it genuinely strong and verifiable, no hidden instructions to reviewers, limitations stated openly.
- **Implemented.** README rewrite with Mermaid architecture, quickstart, results table linked to reports, locked-set protocol, limitations; `docs/design.md`, `docs/evaluation.md`, `docs/components.md`; GitHub Actions CI (ruff + pytest on 3.11/3.12); explicit ruff rules; type hints and docstrings; `tests/test_failsafe_pipeline.py`.
- **Deferred.** `ruff format` across 59 files (to avoid conflicts before the stack merges); a LICENSE (team's decision; must respect non-commercial dependencies).

#### Stage 12. Generalisation retrain (12 Dec from 16:38, **in progress**)

- **Wanted.** MELD AUROC from 0.63/0.66 toward ~0.68 to 0.72 without big losses elsewhere.
- **Plan being executed in the "Apply component decisions to EMOTE" thread.** Add MELD's train split (locked MELD dev untouched), augmentation (speed, reverb, pink/babble noise 5 to 20 dB, phone band, gain), corpus weighting and stronger regularisation; choose on development data (RAVDESS, MELD test) with CREMA-D as a guard; re-check LibriSpeech false alarms and re-tune the prior; ship only if net better; report by morning IST.
- **Status at writing.** MELD train (9,988 clips) downloaded, augmentation written, feature extraction running. **No results yet. Nothing in this handover reflects the retrained model.**

### 2.3 Original 25-milestone checklist, current status

| # | Milestone (MBRR, 7 Dec) | Status |
|---|---|---|
| 1 | Generate Monte Carlo simulation dataset | Done by the team outside the repo; never pushed. **Abandoned** as an input on 10 Dec. |
| 2 | Validate Monte Carlo dataset | **Abandoned** (replaced by fitting on real EMOTE output). |
| 3 | Audio file and microphone input | **Merged** (file); mic **implemented**, used on the laptop self-test; MBRR's live-voice run not yet reported. |
| 4 | Voice Activity Detection | **Merged**. |
| 5 | openSMILE feature extraction | **Merged**. |
| 6 | Silence and response latency tracking | **Merged** (response latency needs an assistant calling `mark_agent_turn_end`; only exercised in tests and stitched calls). |
| 7 | Five-second rolling window | **Merged**. Alternatives **deferred**. |
| 8 | Adaptive personal baseline | **Merged**, guards **implemented (open PR)**; contamination still 48% (**partial**). |
| 9 | Obtain English emotion datasets | Done (CREMA-D, RAVDESS, MELD, LibriSpeech; not in git). |
| 10 | Train EMOTE models | **Implemented (open PR)**; retrain **in progress**. |
| 11 | EMOTE confidence estimation | **Implemented (open PR)**. |
| 12 | Monte Carlo trajectory matching | **Implemented** as particle-filter reweighting (open PR). |
| 13 | Sequential particle filtering and reweighting | **Implemented (open PR)**. |
| 14 | Rare high-risk trajectory handling | **Not implemented**. |
| 15 | 5/15/30 s forecasting | **Implemented (open PR)**, advisory only. |
| 16 | Deterministic safety controller | **Merged**. |
| 17 | Local Qwen3-4B integration | **Implemented** (PR #12): tool-using HAMILTON agent and handoff briefing agent, run against a real Qwen3-4B in the cloud; laptop latency pending. |
| 18 | HAMILTON decision-making | **Implemented (open PR)**. |
| 19 | Human handoff trigger and explanation | **Implemented (open PR)**; the "handoff" is a mode and an action, no telephony transfer exists. |
| 20 | Simple scripted speaking assistant | **Deferred** (MBRR's call pending); hooks exist (half-duplex gate, UDP). |
| 21 | Real-time demonstration dashboard | **Implemented (open PR)**; laptop run of the full view pending. |
| 22 | Privacy and anonymized logging | **Implemented**: no words, no audio written by the pipeline, identifier-free LLM prompts. Call ids are not anonymised (they are timestamps or file names). |
| 23 | System integration | **Implemented (open PR)** as `air.pipeline`; not merged to main. |
| 24 | Testing and benchmarking | **Implemented**: 208 tests, CI, reports. Locked test set **planned** for Day 3. |
| 25 | GitHub documentation and demo preparation | **Implemented (open PR)**; rehearsal **planned**. |
