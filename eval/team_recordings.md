# Team recordings: Indian English + Indian language matched-text set

**Data.** 33 clips, speakers p1, p2, languages hi, sentences 6, moods {'angry': 10, 'distressed': 10, 'calm': 9, 'stressed': 4}. Self-recorded role-play with written consent; acted moods, not real borrowers. Frozen model, nothing fitted on these clips.

**Upload notes (voice.zip, 2026-12-14).** 41 audio files, no `ratings.csv`, no consent notes in the zip. p1 (female) and p2 (male), Hindi. Scored here: 33 unique Hindi clips. Left out: p1's six "stressed" files, which are byte-identical copies of the matching "distressed" files (one recording carried two labels; the distressed copy is kept), and the single English clip `p1_en_s1_calm` (one clip cannot be scored). p1 has no Hindi calm take of s1. p2 has no s3 or s6.

## Inter-annotator agreement

- No ratings file found.

## Model results (clean)

| Subset | Clips | Distress AUROC | Recall @0.4 | False alarm @0.4 | Recall @0.7 | False alarm @0.7 | UAR 3-state | UAR 5-state | CCC arousal | CCC valence |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 33 | 0.657 | 0.167 | 0.000 | 0.000 | 0.000 | 0.381 | 0.375 | 0.585 | 0.040 |
| lang=hi | 33 | 0.657 | 0.167 | 0.000 | 0.000 | 0.000 | 0.381 | 0.375 | 0.585 | 0.040 |
| speaker=p1 | 17 | 0.750 | 0.333 | 0.000 | 0.000 | 0.000 | 0.444 | 0.556 | 0.679 | 0.176 |
| speaker=p2 | 16 | 0.521 | 0.000 | 0.000 | 0.000 | 0.000 | 0.333 | 0.312 | 0.427 | -0.031 |

By intended mood (share of clips at or above the shipped de-escalate 0.4 / handoff 0.7 lines):

| Mood | Clips | Median distress | ≥0.4 | ≥0.7 |
|---|---|---|---|---|
| angry | 10 | 0.071 | 20% | 0% |
| calm | 9 | 0.023 | 0% | 0% |
| distressed | 10 | 0.048 | 20% | 0% |
| stressed | 4 | 0.023 | 0% | 0% |

Matched text: distress AUROC within each fixed sentence ranges 0.50 to 0.90 (mean 0.67); a text-only model scores 0.50 by construction (same words in every mood).

## Model results (telephone)

| Subset | Clips | Distress AUROC | Recall @0.4 | False alarm @0.4 | Recall @0.7 | False alarm @0.7 | UAR 3-state | UAR 5-state | CCC arousal | CCC valence |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 33 | 0.708 | 0.167 | 0.000 | 0.042 | 0.000 | 0.510 | 0.425 | 0.534 | 0.026 |
| lang=hi | 33 | 0.708 | 0.167 | 0.000 | 0.042 | 0.000 | 0.510 | 0.425 | 0.534 | 0.026 |
| speaker=p1 | 17 | 0.817 | 0.333 | 0.000 | 0.083 | 0.000 | 0.556 | 0.611 | 0.654 | 0.191 |
| speaker=p2 | 16 | 0.562 | 0.000 | 0.000 | 0.000 | 0.000 | 0.458 | 0.375 | 0.350 | -0.059 |

By intended mood (share of clips at or above the shipped de-escalate 0.4 / handoff 0.7 lines):

| Mood | Clips | Median distress | ≥0.4 | ≥0.7 |
|---|---|---|---|---|
| angry | 10 | 0.161 | 10% | 10% |
| calm | 9 | 0.038 | 0% | 0% |
| distressed | 10 | 0.177 | 30% | 0% |
| stressed | 4 | 0.031 | 0% | 0% |

Matched text: distress AUROC within each fixed sentence ranges 0.50 to 1.00 (mean 0.77); a text-only model scores 0.50 by construction (same words in every mood).

## Would a separate Hindi calibration help? (leave-one-speaker-out)

The Hindi mode was meant to start from the English model and calibration and be recalibrated on Hindi only if that is feasible and helps. Check: fit the distress threshold on one speaker's Hindi clips (targeting the English tuning false-alarm rate, 14%), then test on the other speaker. Nothing was fitted and scored on the same clips.

| Fitted on → tested on | Fitted threshold (≈ distress_prior) | False alarm / recall, recalibrated | False alarm / recall, English calibration (0.4) |
|---|---|---|---|
| p2 → p1 (clean) | 0.028 (0.89) | 40% / 83% | 0% / 33% |
| p1 → p2 (clean) | 0.074 (0.73) | 0% / 17% | 0% / 0% |
| p2 → p1 (telephone) | 0.120 (0.62) | 40% / 58% | 0% / 33% |
| p1 → p2 (telephone) | 0.175 (0.51) | 25% / 25% | 0% / 0% |

**Result: not adopted.** The threshold fitted on one speaker does not transfer to the other: it swings between 0.03 and 0.18, and the result ranges from many false alarms (p1) to almost no gain (p2). With 2 speakers and 4–5 calm clips each, it cannot be estimated reliably. In p2's recordings, the upset takes score the same as the calm ones (median 0.02–0.05), so no threshold can separate them. The Hindi mode therefore keeps the English model and calibration unchanged until more Hindi speakers are recorded.
