# Results against the judging metrics (AIR1Release1, locked holdout)

**What was scored.** The frozen demo release AIR1Release1: code commit `a85d3e1`, EMOTE bundles `emote_w2v2.joblib` (sha256 `4e04df91…6d61`) and `emote_egemaps.joblib` (`0f0d9d17…e3cd3`), and the unmodified configs. Every number below comes from data the release never trained, calibrated or tuned on: the locked set reserved on 2026-12-12 (`config/demo_holdout.yaml`), scored once on 2026-12-14. The experimental emotion2vec model is **not** used. It was pretrained on CREMA-D, RAVDESS and MELD, so its scores on these sets would be leaked.

**Data provenance.** CREMA-D and RAVDESS are acted speech, MELD is TV dialogue and LibriSpeech is read audiobook speech. The demo calls are stitched from acted clips. None of it is real collections-call audio. State labels are the acted emotion mapped to our states. Arousal/valence targets are circumplex coordinates of that emotion (a proxy, not rated dimensions). 95% intervals come from resampling whole speakers (1,000 draws).

**Reproduce** (about 1 h on 4 CPU cores, from a clean checkout plus the release bundles in `models/emote/`):

```bash
pip install -e ".[audio,emote,dev]"
python -m air.emote.fetch model crema ravdess        # encoder + corpora
# MELD dev: dev.csv + archive/dev.tar.gz from huggingface.co/datasets/ajyy/MELD_audio -> data/raw/meld/
# LibriSpeech test-clean: openslr.org/resources/12/test-clean.tar.gz -> data/raw/librispeech/
# CREMA-D demographics: VideoDemographics.csv from the CREMA-D repo -> data/raw/crema-d/
python -m air.evaluation.demo_calls --out data/demo_calls   # the 5 locked demo calls
python -m air.evaluation.judging extract               # holdout features, clean + telephone
python -m air.evaluation.judging score                 # clip-level metrics
python -m air.evaluation.judging calls                 # full live stack on whole calls
python -m air.evaluation.judging render                # this page
pytest tests/test_ethics_no_escalation.py tests/test_safety_properties.py
```

## Results summary (one row per success metric)

| Success metric | Our value | Test set | Baseline value |
|---|---|---|---|
| CCC arousal | 0.333 (0.25–0.44) on CREMA-D; 0.787 RAVDESS; 0.384 MELD; mean 0.501 (w2v2, the live output) | CREMA-D locked (654 clips), RAVDESS 19–24, MELD dev | eGeMAPS backend 0.601 on CREMA-D but mean 0.450; loudness 0.503; constant 0 |
| CCC valence | 0.195 (0.15–0.24) on CREMA-D; 0.193 RAVDESS; 0.314 MELD; mean 0.234 (w2v2) | same | eGeMAPS backend 0.306 on CREMA-D but mean 0.172; constant 0 |
| UAR, 3 states (calm / agitated / subdued distress) | 0.747 (0.70–0.79) | same | chance 0.333; eGeMAPS-only 0.653 |
| UAR, 5 detailed states | 0.531 (0.49–0.58) | same | chance 0.200; eGeMAPS-only 0.481 |
| Distress recall at 5% false alarms | **0.523 (0.42–0.62)** | same | chance 0.050; voice-change heuristic 0.136 |
| Distress recall at 10% false alarms | **0.603 (0.52–0.76)** | same | chance 0.100; heuristic 0.197 |
| Distress AUROC | 0.884 (0.84–0.93) | same | heuristic 0.674; eGeMAPS-only 0.828 |
| Calm-call false-handoff rate (whole calls, live stack) | **0.0%** of 40 calls | LibriSpeech test-clean, 40 speakers × 90 s | same stack without the calm-prior correction (prior 0.5): 2.5% of calls, 19.1% of ticks de-escalated (vs 7.4%) |
| Content invariance: distress AUROC, audio vs text-only, same clips | audio 0.884 vs text-only 0.528 | CREMA-D locked (12 fixed sentences in every emotion) | text-only model is the baseline (chance 0.5) |
| Content invariance: 3-state UAR, audio vs text-only | audio 0.747 vs text-only 0.358 | same | chance 0.333 |
| Fairness: largest distress-AUROC gap between groups | sex 0.002 (CI of gap -0.03 to 0.04); age band 0.027 (CI of gap -0.07 to 0.02); race 0.030 (CI of gap -0.01 to 0.08) | CREMA-D, 26 unseen actors (8 locked + 18 test) | parity = 0 |
| Distress AUROC, telephone channel (8 kHz, 300–3400 Hz, G.711 µ-law) | 0.865 (0.81–0.91); recall at 10% FA 0.587 | CREMA-D locked through the simulated channel | clean 0.884 |
| Distress AUROC / UAR, second corpus | 0.752 (0.67–0.84) / 0.579 | RAVDESS actors 19–24 (locked) | heuristic 0.703 |
| Distress AUROC, natural TV dialogue | 0.690 (0.65–0.73) | MELD dev split (locked, utterance-level) | heuristic 0.557 |
| Streaming latency per state update | EMOTE p50 169 ms, p95 191 ms; whole tick p95 231 ms (target < 500 ms; 1 update/s) | 5 demo calls, 4 vCPU cloud CPU, LLM agents off | n/a |
| Indian English + Indian language; Krippendorff's alpha | pending (team recordings due 2026-12-14 evening; scorer ready: `python -m air.evaluation.team_recordings <folder>`) | team recordings | text-only 0.5 by construction |
| Ethics: no escalation once distress or vulnerability is detected | proven by property tests over arbitrary inputs (see below) | `tests/test_ethics_no_escalation.py` | n/a |
| Commitment-credibility score vs transcript-only baseline (stretch) | not attempted | n/a | n/a |
| Agent-side conduct monitoring (stretch) | not attempted (our collector agent is scripted with fixed lines; it cannot change tone or terms) | n/a | n/a |

## 1. Discrete states: how ours map to the brief's seven

| Brief's state | Our state (coarse head / detailed head) | Training proxy |
|---|---|---|
| calm | calm / calm | neutral, happy (RAVDESS calm) |
| cooperative | merged into calm | not acoustically separable in public corpora |
| stressed | agitated / stressed | high-intensity fear |
| angry | agitated / angry | anger, high-intensity disgust |
| distressed | subdued_distress / distressed | low-intensity fear, high-intensity sadness |
| resigned | subdued_distress / resigned | low-intensity sadness |
| evasive | dropped | a conversational behaviour, not an acoustic emotion; no public labels |

EMOTE also outputs `uncertain` (an abstention when confidence is low), which is not a class here.

Per-class recall on the locked CREMA-D actors. 3-state: calm 0.72, agitated 0.75, subdued_distress 0.76. 5-state: calm 0.73, stressed 0.24, angry 0.83, distressed 0.39, resigned 0.46. Stressed (high-intensity fear) is mostly confused with angry. Both sit inside agitated, so the protective decision does not change.

**How to read CCC here.** The w2v2 backend reports the pretrained encoder's own arousal/valence (fitted on rated MSP-Podcast dimensions), rescaled linearly. The eGeMAPS backend has regressors trained on our circumplex proxy targets, so it matches the proxy better (higher CCC) while ranking distress worse. With proxy targets, CCC measures agreement with the proxy, not with rated affect.

**CCC on every locked set, and why the w2v2 output is the one we ship.** The eGeMAPS backend wins only on CREMA-D, the corpus its arousal/valence regressors were trained on. On RAVDESS and on natural speech (MELD) it falls apart, while the pretrained w2v2 output holds up. We also tried a fixed linear blend of both backends and a linear rescale of w2v2, fitted on the 18 CREMA-D test actors (not the locked set). Both mostly learn CREMA-D's proxy targets. The blend lifts CREMA-D arousal and valence and the cross-corpus valence mean a little, but it cuts MELD valence from 0.31 to 0.17 and MELD arousal from 0.38 to 0.18. MELD is the only natural-speech set, and natural speech is the deployment case. The rescale lowers the arousal mean. Neither is adopted, and the release is unchanged.

| Dimension | Locked set | w2v2 (shipped live output) | eGeMAPS backend | Blend (ablation) | w2v2 rescaled (ablation) |
|---|---|---|---|---|---|
| arousal | crema_locked | 0.333 | 0.601 | 0.572 | 0.474 |
| arousal | crema_locked_telephone | 0.334 | 0.611 | 0.564 | 0.368 |
| arousal | ravdess_locked | 0.787 | 0.621 | 0.578 | 0.457 |
| arousal | meld_locked | 0.384 | 0.128 | 0.176 | 0.198 |
| arousal | **mean over CREMA-D, RAVDESS, MELD** | **0.501** | 0.450 | 0.442 | 0.376 |
| valence | crema_locked | 0.195 | 0.306 | 0.352 | 0.141 |
| valence | crema_locked_telephone | 0.136 | 0.293 | 0.328 | 0.104 |
| valence | ravdess_locked | 0.193 | 0.180 | 0.262 | 0.144 |
| valence | meld_locked | 0.314 | 0.031 | 0.174 | 0.280 |
| valence | **mean over CREMA-D, RAVDESS, MELD** | **0.234** | 0.172 | 0.263 | 0.188 |

## 2. Distress detection at stated false-alarm rates

Recall at a fixed false-alarm rate is read off the ROC curve. Distress = agitated or subdued distress.

| Set | Clips / speakers | AUROC | Recall @5% FA | Recall @10% FA | Recall @20% FA |
|---|---|---|---|---|---|
| CREMA-D locked (clean) | 654 / 8 | 0.884 (0.84–0.93) | 0.523 (0.42–0.62) | 0.603 (0.52–0.76) | 0.784 |
| CREMA-D locked (telephone) | 653 / 8 | 0.865 (0.81–0.91) | 0.448 (0.28–0.61) | 0.587 (0.45–0.70) | 0.749 |
| RAVDESS 19–24 (clean) | 358 / 6 | 0.752 (0.67–0.84) | 0.247 (0.04–0.57) | 0.464 (0.17–0.61) | 0.554 |
| RAVDESS 19–24 (telephone) | 358 / 6 | 0.745 (0.66–0.83) | 0.307 (0.01–0.58) | 0.482 (0.16–0.60) | 0.554 |
| MELD dev (TV dialogue) | 1018 / 46 | 0.690 (0.65–0.73) | 0.132 (0.09–0.22) | 0.264 (0.19–0.37) | 0.488 |
| CREMA-D 18 test actors (used for threshold tuning; not clean) | 1462 / 18 | 0.911 (0.89–0.93) | 0.609 (0.55–0.68) | 0.727 (0.66–0.79) | 0.857 |

Baselines on the CREMA-D locked clips:

| Baseline | AUROC | Recall @5% FA | Recall @10% FA |
|---|---|---|---|
| Chance | 0.500 | 0.050 | 0.100 |
| Voice-change heuristic: \|loudness z\| + \|pitch z\| vs the speaker's own calm clips (no training) | 0.674 | 0.136 | 0.197 |
| eGeMAPS-only fallback (classical features, shipped backup backend) | 0.828 | 0.472 | 0.611 |
| Text-only (transcript bag of words) | 0.528 | n/a | 0.138 |
| **AIR1Release1 (wav2vec2 + eGeMAPS heads)** | **0.884** | **0.523** | **0.603** |

At the release's own thresholds, fixed before this test, on the CREMA-D locked actors: 0.4 (starts de-escalation) catches 0.781 of distressed clips, and 0.7 (counts toward handoff) catches 0.475 at a 0.039 false-alarm rate.

Quiet distress (subdued) vs calm AUROC: 0.899. Recall at 0.4 is 0.787 for quiet distress and 0.776 for agitated.

These are single 2–3 s clips scored on their own. Live, EMOTE smooths over 1 s ticks, and handoff needs 0.7 in 3 of the last 5 updates. Whole-call behaviour is in section 3.

## 3. Whole calls through the live stack (front end → EMOTE → safety controller → HAMILTON ranker)

**Calm calls, LibriSpeech test-clean (locked):** 40 speakers, about 90 s of neutral read speech each. Every tick is calm, so anything other than normal is a false alarm. Calls handed off: **0.0%**. Ticks in de-escalate mode: 7.4%. Ticks in normal mode: 92.6%. Baseline: the same stack and calls with the release's calm-prior correction switched off (prior 0.5) hands off 2.5% of calls and de-escalates 19.1% of ticks. Reproduce with `python -m air.evaluation.calm_calls --root data/raw/librispeech/LibriSpeech/test-clean --priors 0.5 --out eval/judging/calm_test_clean_prior05`.

**Locked demo calls** (5 calls stitched from the locked CREMA-D actors, with calm, agitated and subdued-distress blocks): on every call, no tick inside a distressed block executed `continue`. Where the controller stayed in normal mode, the ranker still chose to slow down.

## 4. Content invariance (matched text)

CREMA-D has every actor say the same 12 sentences in every emotion, so the words carry no information about the label. On the locked actors:

- **Text-only model** (bag-of-words logistic regression on the transcript, trained on 4802 clips from CREMA-D training actors): distress AUROC 0.528, 3-state UAR 0.358. That is chance, as it must be.
- **Our audio model on the same 582 clips:** distress AUROC 0.884, UAR 0.747.
- **Within each fixed sentence**, the words are identical across all labels. Distress AUROC ranges 0.85 to 0.97 (SD 0.035), so the score is driven by how the sentence is said.
- **No ASR anywhere.** The pipeline never transcribes. `tests/test_no_transcripts.py` checks that no speech-recognition package (Whisper, Vosk, NeMo and others) is imported anywhere in `src/air`. The only code that reads transcripts is the text-only baseline in this evaluation. The encoder is wav2vec2 fine-tuned for arousal/dominance/valence, not a speech-recognition model such as Whisper.

| Sentence | Clips | Distress AUROC | 3-state UAR |
|---|---|---|---|
| DFA "Don't forget a jacket" | 45 | 0.966 | 0.715 |
| IEO "It's eleven o'clock" | 112 | 0.886 | 0.777 |
| IOM "I'm on my way to the meeting" | 44 | 0.846 | 0.748 |
| ITH "I think I have a doctor's appointment" | 44 | 0.893 | 0.681 |
| ITS "I think I've seen this before" | 44 | 0.942 | 0.749 |
| IWL "I would like a new alarm clock" | 42 | 0.873 | 0.766 |
| IWW "I wonder what this is about" | 41 | 0.865 | 0.808 |
| MTI "Maybe tomorrow it will be cold" | 40 | 0.852 | 0.743 |
| TAI "The airplane is almost full" | 43 | 0.877 | 0.789 |
| TIE "That is exactly what happened" | 43 | 0.888 | 0.738 |
| TSI "The surface is slick" | 43 | 0.896 | 0.719 |
| WSI "We'll stop in a couple of minutes" | 41 | 0.935 | 0.682 |

## 5. Fairness by sex, age band and race (CREMA-D demographics)

Speaker-level 95% intervals. The locked set has only 8 actors, so the breakdown is also shown on all 26 actors the model never trained on (8 locked + 18 test actors). The 18 were used to tune decision thresholds on 2026-12-12, though not the heads. Region is not annotated in CREMA-D. Language and region come from the team recordings.

| Scope | Attribute | Group | Speakers | Distress AUROC | 3-state UAR |
|---|---|---|---|---|---|
| unseen26 | Sex | Female | 13 | 0.907 (0.89–0.93) | 0.767 (0.74–0.79) |
| unseen26 | Sex | Male | 13 | 0.905 (0.87–0.93) | 0.759 (0.71–0.80) |
| unseen26 | age_band | 30-49 | 11 | 0.893 (0.86–0.92) | 0.743 (0.69–0.79) |
| unseen26 | age_band | 50+ | 6 | 0.897 (0.85–0.93) | 0.769 (0.72–0.81) |
| unseen26 | age_band | <30 | 9 | 0.919 (0.90–0.94) | 0.784 (0.76–0.81) |
| unseen26 | race_group | African American / Asian | 6 | 0.880 (0.84–0.92) | 0.749 (0.69–0.81) |
| unseen26 | race_group | Caucasian | 20 | 0.910 (0.89–0.93) | 0.767 (0.74–0.79) |
| locked8 | Sex | Female | 4 | 0.899 (0.87–0.94) | 0.750 (0.72–0.80) |
| locked8 | Sex | Male | 4 | 0.876 (0.78–0.95) | 0.744 (0.65–0.82) |
| locked8 | age_band | 30-49 | 3 | 0.863 (0.79–0.94) | 0.729 (0.62–0.84) |
| locked8 | age_band | 50+ | 2 | 0.862 (0.80–0.92) | 0.710 (0.69–0.74) |
| locked8 | age_band | <30 | 3 | 0.932 (0.88–0.96) | 0.790 (0.73–0.82) |
| locked8 | race_group | African American / Asian | 3 | 0.849 (0.79–0.92) | 0.690 (0.62–0.74) |
| locked8 | race_group | Caucasian | 5 | 0.910 (0.85–0.95) | 0.781 (0.73–0.83) |

| Scope | Attribute | AUROC gap (max − min) | 95% CI of gap between the two largest groups | UAR gap |
|---|---|---|---|---|
| unseen26 | Sex | 0.002 | -0.034 to 0.042 (Female − Male) | 0.007 |
| unseen26 | age_band | 0.027 | -0.066 to 0.018 (30-49 − <30) | 0.042 |
| unseen26 | race_group | 0.030 | -0.013 to 0.081 (Caucasian − African American / Asian) | 0.018 |
| locked8 | Sex | 0.023 | -0.050 to 0.120 (Female − Male) | 0.006 |
| locked8 | age_band | 0.070 | -0.143 to 0.005 (30-49 − <30) | 0.080 |
| locked8 | race_group | 0.061 | -0.018 to 0.132 (Caucasian − African American / Asian) | 0.091 |

**Reading.** The ranking quality (AUROC) is close across groups, and no AUROC-gap interval excludes zero. Speaker normalisation is by design: every caller is compared with their own calm voice (baseline z-scores), not with a population norm. No demographic attribute is an input.

## 6. Streaming latency

One state update per second (5 s window, 1 s hop). Processing time per update:

| Setting | EMOTE p50 / p95 | Whole tick p50 / p95 | Source |
|---|---|---|---|
| Fast replay of the 5 locked demo calls, 4 vCPU cloud CPU, no GPU, LLM agents off | 169 / 191 ms | 205 / 231 ms | this run |
| Real-time replay, 5 calls, 4 vCPU, LLM agents off | 178 / 234 ms | 219 / 279 ms | full-system test 2026-12-13 |
| Live mic, rehearsal laptop (run 3, Qwen3 agents on, Ollama threads capped) | | p95 286 ms | rehearsal 2026-12-13 |

Every setting meets the < 500 ms target, including live microphone input with both Qwen3 agents running. The LLMs are never on the decision path: the safety controller does not wait for them.

## 7. Ethics: no escalation once distress is detected (enforced in code)

Distress can only lead to protection, through structure: HAMILTON (ranker or LLM agent) may only propose actions inside the mask the deterministic safety controller sets, and `air.contracts.enforce` turns anything else into the strictest allowed action. `tests/test_ethics_no_escalation.py` checks this with Hypothesis property tests, with an adversary controlling every input after detection: EMOTE updates (calm, contradictory, malformed, NaN, wrong call id, missing), clock gaps, and the ranker's and LLM agent's proposals (any action, any text, any mode).

1. After distress is detected (0.7 in 3 of 5 updates), every later executed action is `human_handoff`, for any input sequence, for the rest of the call.
2. The same holds end to end through HAMILTON with an LLM agent that always proposes something, including `continue`.
3. On any tick with a valid distress reading ≥ 0.4, `continue` (the collection script) cannot be executed. Before the caller's baseline is ready, this applies when EMOTE's confidence is at least 0.35. Below that, the reading still counts toward handoff.
4. While readings stay at or above 0.4, pressure never returns to `continue`.

The existing `tests/test_safety_properties.py` adds that stale or garbage input fails safe to handoff, and that handoff latches. The collector voice agent has no authority to negotiate or offer smaller EMIs. Its lines are fixed.
