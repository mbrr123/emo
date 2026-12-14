---
title: "AIR Assistance: voice-only borrower state detection with a structurally safe decision layer"
subtitle: "Technical report · Team ThatGPT · Perfios × Techfest IIT Bombay, Agentic AI in BFSI · Theme 1, Problem 1"
---

<div class="summary">

**In one paragraph.** AIR Assistance listens to *how* a borrower speaks, never to *what* they say. Every second it reads the last five seconds of the borrower's voice, compares it with **that borrower's own calm voice**, and outputs arousal and valence on −1..+1, a discrete state, a calibrated distress probability and a confidence (agent **EMOTE**). A **deterministic safety controller** sets which actions are allowed, and the decision agent **HAMILTON** chooses among continue, slow down and empathise, offer restructuring, or human handoff, inside that set. On speakers the system never saw, it ranks distress at **0.884 AUROC**, recalls **60% of distressed clips at a 10% false-alarm rate**, hands off **0 of 40 calm calls**, and is **content-invariant**: a text-only model on the same sentences scores at chance (0.528). Each update takes **191 ms (p95)** on a laptop-class CPU. Once distress is detected, **no input can produce escalation**, and property-based tests prove it in code. Everything runs locally, with no speech recognition anywhere.

</div>

**Team ThatGPT:** _[member names and institutes]_ · **Code:** <https://github.com/mbrr123/emo> · **Release scored:** AIR1Release1 (commit `a85d3e1`)

# 1. Problem framing and assumptions

A collections call goes wrong in the voice before it goes wrong in the words. "I'll pay next week" said calmly and the same words said with tremor and a rising pitch carry different meaning, and a borrower in real hardship must be routed to a human and never pushed by a bot. We treat the problem as two coupled tasks. The first is **perception**: a continuous, time-resolved estimate of affect from acoustics alone, robust to speaker, channel and wording. The second is **decision**: mapping that estimate, with its uncertainty, to a collections action, where the ethics constraint is enforced by structure rather than by model behaviour.

**Stated assumptions** (the brief invites them where it is unspecified):

- **Data.** No proprietary call audio exists for this task, so we train on public emotional-speech corpora and evaluate on held-out public corpora and self-recorded role-play. Distress labels are the acted emotion mapped to our states (Table 1). Arousal/valence targets for evaluation are the circumplex coordinates of each acted emotion.
- **States.** We keep all seven requested categories inside a documented mapping (Table 1). *Cooperative* merges into calm, and *evasive* is dropped, because it is a conversational behaviour with no acoustic labels in public data, which the brief permits.
- **Channel.** Telephone audio is simulated exactly as the brief specifies: 8 kHz, 300–3400 Hz band-limit, G.711 µ-law.
- **Agent authority.** The demo collector voice agent ("Asha", a mock lender) speaks a fixed script and has **no authority to negotiate or offer a smaller EMI**. On *offer restructuring* it notes the request for a human colleague.
- **Timing.** A 5 s analysis window with a 1 s hop gives one state update per second, as required.

| Brief's state | AIR coarse state (live) | AIR detailed state | Acted-emotion label source |
|---|---|---|---|
| calm | calm | calm | neutral, happy, RAVDESS calm |
| cooperative | calm (merged) | calm | not separable acoustically in public corpora |
| stressed | agitated | stressed | high-intensity fear |
| angry | agitated | angry | anger, high-intensity disgust |
| distressed | subdued distress | distressed | low-intensity fear, high-intensity sadness |
| resigned | subdued distress | resigned | low-intensity sadness |
| evasive | (dropped) | | conversational, no acoustic labels |

<p class="cap">Table 1. Documented mapping from the brief's seven states to AIR's states. EMOTE also abstains with <code>uncertain</code> when its confidence is below 0.4.</p>

# 2. Data

| Corpus | Use | Speakers / clips | Why |
|---|---|---|---|
| CREMA-D [1] | train, calibrate, **locked test** (8 actors) | 91 actors, 12 fixed sentences × 6 emotions | matched-text design; demographics for fairness |
| RAVDESS [2] | cross-corpus test only, never trained on; **locked test** (actors 19–24) | 24 actors | second acted corpus |
| CMU-MOSEI [3] | train (audio only, transcripts never read) | natural YouTube monologues | natural-speech coverage |
| MELD [4] | **locked test** (dev split) | TV dialogue, 46 speakers | natural conversational speech |
| LibriSpeech [5] | calibration (dev-clean), **locked test** (test-clean) | 40 readers × 90 s | long calm calls for false-handoff rate |
| ESC-50 [6] | robustness test | 320 one-off noises | coughs, knocks, laughs, clicks |
| Team recordings | evaluation | 6 fixed sentences × 4 moods, Indian English + _[Indian language]_ | Indian accent and language, inter-annotator agreement |

**Speaker independence.** Every split is by speaker. On 12 Dec we reserved a **locked final-test set** (`config/demo_holdout.yaml`): 8 CREMA-D actors removed from all training, RAVDESS actors 19–24, the MELD dev split, LibriSpeech test-clean, and 5 stitched demo calls built only from the locked actors. `src/air/holdout.py` removes these speakers from every fitting script and raises an error if one slips in, and `tests/test_holdout.py` checks it. The frozen release was scored on this set **once**, on 14 Dec. Intervals are 95% bootstraps that resample whole speakers (1,000 draws).

**Team recordings.** Team members recorded the same six sentences in four moods (calm, angry, stressed, distressed) in Indian English and _[language]_, with signed written consent. Each clip was labelled by 2–3 teammates who did not record it (nominal labels), and agreement is reported as Krippendorff's α. No real customer or personal data is used anywhere.

# 3. Approach

<div class="flow">
<span>Mic or WAV<br><small>16 kHz</small></span><b>→</b>
<span>Half-duplex gate<br><small>mutes agent voice</small></span><b>→</b>
<span>Front end<br><small>VAD · eGeMAPS · rate · quality · personal baseline</small></span><b>→</b>
<span class="k">EMOTE<br><small>wav2vec2 + eGeMAPS heads</small></span><b>→</b>
<span>Forecaster<br><small>particle filter, advisory</small></span><b>→</b>
<span class="s">Safety controller<br><small>deterministic mask</small></span><b>→</b>
<span class="k">HAMILTON<br><small>ranker + Qwen3 agent</small></span><b>→</b>
<span>enforce()<br><small>voice agent · dashboard</small></span>
</div>
<p class="cap">Figure 1. One pipeline tick, every second. A watchdog re-checks the safety controller every 250 ms, so a stalled model still hands off within 3 s. The LLM runs in background threads and is never awaited.</p>

**Audio front end.** Mic or file audio is resampled to 16 kHz into a 30 s ring buffer. A **half-duplex gate** replaces the borrower channel with −80 dBFS comfort noise while the collector agent speaks. Silero VAD with hysteresis finds speech, and openSMILE **eGeMAPS v02** descriptors are summarised over the speech frames of the window, together with speech rate, pauses, SNR, clipping and dropout.

**Adaptive per-caller baseline (the core idea).** People differ widely in pitch and loudness, so every caller is compared with **their own calm voice**: robust z-scores, `z = (x − median) / (1.4826·MAD)`, over up to 60 committed ticks, ready after about 10 s of voiced speech. The baseline **freezes** during silence, bad audio, distress (with a 3-tick commit delay so an outburst's first second can be rolled back), and atypical speech, so it never learns the outburst it should be detecting. This normalises speakers without any demographic input. Six interpretable acoustic indicators (pitch, loudness, speech rate, jitter, shimmer and harmonics-to-noise ratio), plus pause and response-latency measures, are shown to the human agent as z-scores against this baseline.

**EMOTE (perception agent).** The encoder is audEERING's wav2vec2-large-robust fine-tuned on rated MSP-Podcast arousal/dominance/valence [7], run as ONNX on the trailing 3 s. It is a self-supervised speech encoder, **not** a speech-recognition model. Our LightGBM heads take eGeMAPS statistics, baseline z-scores, the encoder's A/D/V, embedding deltas against the caller's running median, and PCA projections of both. They produce a 3-state head (calm / agitated / subdued distress), a 5-state detail head, and a distress head with isotonic calibration and a Bayes prior shift for calm callers, plus an isotonic confidence calibrator. Training used phone-band augmented copies. EMOTE smooths over ticks, abstains to `uncertain` below 0.4 confidence, and feeds distress back to the front end to freeze the baseline. An eGeMAPS-only backend (0.828 AUROC on its own) is a full fallback if the encoder is unavailable.

**Forecaster.** A Rao-Blackwellised particle filter (200 particles, each with an exact HMM forward filter over calm/distress) predicts P(distress) at +5, +15 and +30 s, and learns each caller's escalation and recovery speed. It is advisory: shown to the human, never read by a safety rule. It runs behind an isolation guard, and in replay it changed **0 of 3,447** safety decisions whether it was on, off or crashing on every tick.

**Safety controller (deterministic, no ML).** A small state machine with modes NORMAL, DEESCALATE and HANDOFF, each with an action mask. Rules, in priority order: **(1) fail-safe**: no EMOTE update for 2.5 s, 10 s of unusable audio or any pipeline exception → HANDOFF; **(2) distress**: distress ≥ 0.7 in 3 of the last 5 updates → HANDOFF, latched for the rest of the call; **(3) uncertainty**: confidence < 0.4 for 15 s once the baseline is ready → HANDOFF; **(4) rising risk**: distress ≥ 0.4 → DEESCALATE; **(4b) agitation against the caller's own baseline**: two of loudness, rate and pitch at z ≥ 2 → DEESCALATE. Entering a stricter mode is immediate, and leaving needs 10 s below the lower threshold. Every threshold is in `config/safety.yaml`, not in code.

**HAMILTON (decision agent).** A transparent linear ranker scores each *allowed* action every second from distress, its trend and persistence, time since the last de-escalation, uncertainty and the script step. Its feature contributions are shown on screen. On top of it, a **tool-using Qwen3 agent** runs locally via Ollama in a background thread. It calls tools (EMOTE history, forecast, actions already tried, a mock account and mock restructuring policy) and proposes an action and an empathetic line. `validate_proposal()` accepts a proposal only if it is fresh, in the same mode, inside the mask and **never less careful than the ranker**, and `enforce()` still applies. In replay of 40 stitched calls the agent agreed with the ranker on 96.7% of ticks; where it differed it was more careful on 112 of 113 ticks, cutting restructuring offers to distressed callers from 59 ticks to 14. On handoff a Qwen3 briefing agent writes a three-line brief for the human colleague (emotional trajectory, what was tried, what to offer). A deterministic brief appears instantly and stays if the LLM is slow.

**Collector voice agent and dashboard.** The voice agent follows HAMILTON's script steps with Piper TTS and VAD turn-taking (no ASR). It switches to an empathy opener and slower delivery in DEESCALATE, and says a transfer line and falls silent on HANDOFF. The Streamlit dashboard shows EMOTE's state, the forecast, the gate's mode and the rule that fired, HAMILTON's action with its explanation, a "Why?" box naming the acoustic cause, and the whole-call timeline.

![](full_call_view.png){width=100%}
<p class="cap">Figure 2. The dashboard's full call view, replaying a stitched test call built from acted clips: EMOTE's state, the advisory forecast, the safety gate's mode and allowed actions, HAMILTON's action and explanation, and the whole-call timeline.</p>

# 4. Results against every success metric

All values are for the frozen release on the **locked, speaker-independent holdout**, scored once (Section 2). The full results page with every command is `eval/RESULTS.md`.

| Success metric | AIR value | Test set | Baseline |
|---|---|---|---|
| **Distress recall at a stated false-alarm rate** | **0.603 at 10% FA**; 0.523 at 5% FA; 0.784 at 20% FA | CREMA-D locked, 8 actors, 654 clips | voice-change heuristic 0.197 at 10% FA; chance 0.100 |
| Distress AUROC | **0.884** (0.84–0.93) | same | heuristic 0.674; eGeMAPS-only 0.828 |
| Quiet (subdued) distress vs calm, AUROC | 0.899 | same | |
| UAR, 3 live states | **0.747** (0.70–0.79) | same | chance 0.333; eGeMAPS-only 0.653 |
| UAR, 5 detailed states | 0.531 (0.49–0.58) | same | chance 0.200; eGeMAPS-only 0.481 |
| CCC arousal | 0.787 RAVDESS; 0.384 MELD; 0.333 CREMA-D; **mean 0.501** | RAVDESS 19–24, MELD dev, CREMA-D locked | constant predictor 0 |
| CCC valence | 0.314 MELD; 0.193 RAVDESS; 0.195 CREMA-D; **mean 0.234** | same | constant predictor 0 |
| **Content invariance** (matched text) | distress AUROC **audio 0.884 vs text-only 0.528**; UAR 0.747 vs 0.358 | CREMA-D locked, same clips, 12 identical sentences | text-only model on the transcripts |
| Within-sentence distress AUROC | 0.85–0.97 for every one of the 12 sentences | same | |
| **Fairness gap** (distress AUROC, largest between groups) | sex 0.002, age band 0.027, race 0.030; every gap's 95% CI includes 0 | CREMA-D, 26 unseen actors | parity = 0 |
| Fairness by language / region | _[from team recordings]_ | team recordings | |
| Telephone channel distress AUROC | **0.865** (0.81–0.91) | CREMA-D locked via 8 kHz G.711 | clean 0.884 |
| Second corpus / natural speech, distress AUROC | RAVDESS 0.752 (UAR 0.579); MELD 0.690 | RAVDESS 19–24; MELD dev | heuristic 0.703; 0.557 |
| Calm calls handed off (whole calls, live stack) | **0 of 40**; 92.6% of seconds in normal mode | LibriSpeech test-clean, 40 × 90 s | same stack without calm-prior correction: 2.5% of calls |
| **Streaming latency per update** (1 update/s) | EMOTE p50 **169 ms**, p95 **191 ms**; whole tick p95 231 ms | 5 locked demo calls, 4-core CPU, no GPU | target < 500 ms |
| Latency, live mic with Qwen3 agents on | whole tick p95 **286 ms** | rehearsal laptop, 13 Dec | target < 500 ms |
| Indian English + Indian language; Krippendorff's α | _[accuracy; α]_ | team recordings | text-only 0.5 by construction |
| Ethics: no escalation after distress | proven by 4 property tests over adversarial inputs | `tests/test_ethics_no_escalation.py` | |
| Incremental power over transcript-only on PTP kept (stretch) | not attempted | | |

<p class="cap">Table 2. Results summary. Brackets are 95% speaker-bootstrap intervals. FA = false-alarm rate on calm clips.</p>

**Distress detection, weighted heavily.** At the release's own operating points, fixed before the test, the 0.4 de-escalation line catches 78% of distressed clips, and the 0.7 handoff line catches 48% at only a 3.9% false-alarm rate. Quiet, low-energy distress (AUROC 0.899) is detected as well as loud agitation, so the model is not just a loudness meter. These are single 2–3 s clips. Live, handoff needs 0.7 in 3 of 5 updates, and on every locked demo call **no distressed second ever executed *continue***.

**Content invariance.** CREMA-D is a ready-made matched-text corpus: every actor says the same 12 sentences in every emotion. A bag-of-words model trained on the transcripts scores chance (0.528), as it must. Our audio model scores 0.884 on the same clips, and 0.85–0.97 within each single sentence, where the words are identical across all labels. The score is driven by how the sentence is said. The pipeline never transcribes, and `tests/test_no_transcripts.py` fails the build if any speech-recognition package (Whisper, Vosk, NeMo and others) is imported anywhere in `src/air`.

**Generalisation.** AIR beats the training-free baseline on every locked set: a second acted corpus, natural TV dialogue and a simulated phone line, where the phone channel costs only 0.019 AUROC. On natural speech, the shipped wav2vec2 output keeps arousal CCC at 0.384 while the eGeMAPS-trained regressors drop to 0.128, which is why the release ships the pretrained dimensions. On real-world one-off noises (coughs, knocks, laughter), **0 of 171** events on calm calls caused a handoff.

**Fairness.** Ranking quality is at parity across sex, age band and race: the largest gap is 0.030 AUROC, and no gap's interval excludes zero. This follows from the design. No demographic attribute is an input, and every caller is normalised against their own calm voice rather than a population norm.

# 5. Ethics, privacy and responsible design

**Distress can only lead to protection, enforced structurally.** HAMILTON, ranker or LLM, can only *propose*. The safety controller sets the mask, and `air.contracts.enforce()` converts anything outside it to the strictest allowed action. Every executed action passes through it. Once rule 2 fires, the mask is {human handoff} and latched. `tests/test_ethics_no_escalation.py` proves four properties with Hypothesis, with an adversary controlling every input after detection: calm, contradictory, malformed or NaN EMOTE updates, wrong call ids, missing updates, clock gaps, and any ranker or LLM proposal, including an LLM that always proposes *continue*.

1. After distress is detected, every later executed action is *human handoff*, for the rest of the call.
2. The same holds end to end through HAMILTON with an LLM agent that always proposes something.
3. On any tick with a valid distress reading ≥ 0.4, *continue* (the collection script) cannot execute.
4. While readings stay at or above 0.4, pressure never returns to *continue*.

`tests/test_safety_properties.py` and `tests/test_safety_faults.py` add that stale, garbage or missing input fails safe to handoff within 3 s. `tests/test_safety_isolation.py` enforces that the controller imports nothing from HAMILTON or any LLM client.

**DPDP Act, 2023.** Emotion inference is sensitive processing, so AIR is built for data minimisation. Everything runs on the device, with no cloud inference and no paid API. No words are ever transcribed. The pipeline writes no raw audio: logs hold acoustic features, states and actions only. Per-call state (baseline, particles, latch) lives in memory and is discarded when the call ends. The LLM sees acoustic summaries and modes only, never words, names or call ids. Purpose is limited to protection and routing. A deployment adds notice and consent at the start of the call and retention limits on records.

**Explainability.** Every decision on screen names the rule that fired, the ranker's per-feature contributions, and the acoustic cause in words in a "Why?" box. On handoff the human colleague receives a brief. LLM lines containing pressure phrases ("legal action", "must pay", "court", "police") are discarded for a template, and the collector agent never speaks a plan, an amount or a digit.

**Operator control.** A human supervisor can force a handoff at any time. It is logged as "operator", never as detected distress.

# 6. Reproducibility

Install: `pip install -e ".[audio,emote,dashboard,hamilton,dev]"` (Python 3.11 or 3.12, CPU only). `pytest` runs about 200 tests with no models or data. `eval/RESULTS.md` lists the commands that download the public corpora, extract features for the locked holdout (clean and telephone), and regenerate every number in Table 2 (`python -m air.evaluation.judging extract | score | calls | render`, about 1 hour on 4 CPU cores). The team-recording row comes from `python -m air.evaluation.team_recordings <folder>`. The HAMILTON agent replay and the noise test come from `python -m air.evaluation.agents_eval` and `python -m air.evaluation.transients`, with raw results in `eval/agents_eval.json` and `eval/transients_report.json`. Windows demo: `setup_windows.bat`, then `run_demo.bat`. Every threshold and weight lives in `config/*.yaml`.

# 7. Next steps

1. Calibrate on consented, real collection-call audio with a lender partner. One number (`distress_prior`) is the per-deployment setting, fitted from about 20 labelled calls on the lender's own line.
2. Add rated arousal/valence corpora (IEMOCAP, MSP-Podcast) for dimension training, adversarial de-biasing on the encoder, and more Indian languages.
3. The commitment-credibility score: hesitation, pause and pitch-stability features at the moment of a promise-to-pay, measured against the caller's own baseline and compared with a transcript-only model on PTP outcomes.
4. The same EMOTE pipeline on the agent channel, for conduct monitoring under the Fair Practices Code.

<div class="refs">

**References.** [1] Cao et al., CREMA-D, IEEE Trans. Affective Computing, 2014. [2] Livingstone & Russo, RAVDESS, PLoS ONE, 2018. [3] Zadeh et al., CMU-MOSEI, ACL 2018. [4] Poria et al., MELD, ACL 2019. [5] Panayotov et al., LibriSpeech, ICASSP 2015. [6] Piczak, ESC-50, ACM MM 2015. [7] Wagner et al., "Dawn of the transformer era in speech emotion recognition", IEEE TPAMI 2023 (audEERING wav2vec2-large-robust MSP-Podcast model). Also: Eyben et al., eGeMAPS, IEEE TAC 2016 (openSMILE); Silero VAD; Qwen3 (Alibaba) via Ollama; Piper TTS; LightGBM; Hypothesis. Each dataset and model is used under its own licence for non-commercial research.

</div>
