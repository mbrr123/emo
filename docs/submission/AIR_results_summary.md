---
title: "AIR Assistance: results summary table"
subtitle: "Team ThatGPT · Perfios × Techfest IIT Bombay · Theme 1, Problem 1 · release AIR1Release1 (commit a85d3e1)"
---

One row per success metric in the brief. Every value is for the frozen demo release, scored **once** on a **locked, speaker-independent holdout** reserved on 12 Dec 2026 and never used for training, calibration or tuning. Brackets are 95% intervals from resampling whole speakers (1,000 draws). FA = false-alarm rate on calm clips.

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


**Test sets.** *CREMA-D locked*: 8 actors removed from all training (654 clips, 12 fixed sentences in every emotion, which makes it a matched-text corpus). *RAVDESS 19–24*: 6 actors never trained on. *MELD dev*: natural TV dialogue, 46 speakers. *LibriSpeech test-clean*: 40 readers, 90 s each, run through the full live stack (front end → EMOTE → safety controller → HAMILTON). *Telephone*: the locked CREMA-D clips resampled to 8 kHz, band-limited to 300–3400 Hz and passed through G.711 µ-law. *Fairness*: CREMA-D demographics over all 26 actors the model never trained on. *Team recordings*: Indian English and _[language]_, 6 fixed sentences × 4 moods, signed consent, cross-labelled by teammates.

**Baselines.** *Voice-change heuristic*: |loudness z| + |pitch z| against the speaker's own calm clips, no training. *eGeMAPS-only*: classical openSMILE features with the same heads, no neural encoder. *Text-only*: bag-of-words logistic regression trained on CREMA-D transcripts of the training actors. *Constant predictor*: CCC 0 by definition.

**Distress operating points of the release** (thresholds fixed before the test): de-escalate at 0.4 (recall 0.781), count toward handoff at 0.7 (recall 0.475 at 3.9% FA). Live handoff needs 0.7 in 3 of the last 5 one-second updates.

**Reproduce.** `python -m air.evaluation.judging extract`, then `score`, `calls` and `render` (about 1 h on 4 CPU cores), and `python -m air.evaluation.team_recordings <folder>` for the team row. Full page with per-set, per-class and per-group tables: `eval/RESULTS.md` in the repository.
