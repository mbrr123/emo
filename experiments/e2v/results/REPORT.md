# Experiment: raising EMOTE's accuracy on natural speech (not shipped)

Branch `claude/project-thread-qt1xtl` (off the stage build 8zqygy 712975b), code in `experiments/e2v/`, bundles in
`models/exp_e2v/` (git-ignored). Nothing in `src/`, `models/emote`, docs, PRs or the laptops was changed. The locked
holdout (`config/demo_holdout.yaml`) was not scored. Training was one process on 4 cores.

## Bottom line

Adding emotion2vec+ embeddings **alongside** wav2vec2 is the only change that clearly beats the shipped model on
unseen natural speech: CMU-MOSEI held-out videos 0.699 → 0.733 (base) / 0.737 (large) distress AUROC, MELD test
0.670 → 0.694-0.727, with paired speaker-bootstrap intervals that exclude zero on MOSEI. Replacing wav2vec2 with
emotion2vec does not help with the base model. Longer encoder windows hurt, and speaker history over 20-30 s gives
a small gain on monologues only. The cost is a doubled EMOTE tick (p50 164 → 344 ms with base, 391 ms with large, on 4 cloud vCPUs, which is about
1.1 s on MBRR's i5 laptop, over the 1 s tick budget), one extra false handoff on 40 neutral LibriSpeech calls with base (none with large), and
acted-corpus/stitched-call evaluation that no longer means anything for this model because emotion2vec+ was
trained on CREMA-D and RAVDESS. My recommendation: do not adopt before the 15 December demo; it is a good
post-demo candidate once the stage laptop runs the wav2vec2 path reliably.

## Setup

Same data, splits, heads (LightGBM state / detail / distress), isotonic calibration, early-call blanking and blend
formula as `air.emote.train` for the shipped CREMA-D + phone-band + CMU-MOSEI model (11,766 train / 2,907
calibration rows). The re-built shipped model reproduces the shipped report (MELD 0.670 vs 0.668, MOSEI 0.699,
CREMA-D 0.914 vs 0.911, RAVDESS 0.717 vs 0.723; the eGeMAPS bundle matches exactly), and the shipped bundles
reproduce the full-system stitched-call numbers (0.918 baseline-ready / 0.771 all ticks).

emotion2vec+ features: utterance mean-pooled embedding (768-d base, 1024-d large) to a 64-PC PCA, its own 9-way
log class scores, and both relative to the caller's own neutral reference (the same delta scheme as the wav2vec2
deltas). "blend both" fits the pretrained-only score of the 0.25 blend on wav2vec2 A/D/V plus the emotion2vec
scores instead of A/D/V alone.

emotion2vec+ (HF `emotion2vec/emotion2vec_plus_{base,large}`, FunASR Model Licence 1.1: free use, modification and
sharing, attribution and model names must be kept) runs through `funasr` + CPU torch.

## Clip-level results (distress AUROC; agitated-vs-calm in brackets)

| Model | MELD test | MELD non-cast | MOSEI test | CREMA-D test* | RAVDESS* |
|---|---|---|---|---|---|
| eGeMAPS light backend (shipped fallback) | 0.525 (0.509) | 0.562 | 0.636 (0.648) | 0.836 | 0.658 |
| Shipped (wav2vec2 + eGeMAPS), rebuilt | 0.670 (0.654) | 0.686 | 0.699 (0.712) | 0.914 | 0.717 |
| + emotion2vec base | 0.694 (0.680) | 0.711 | 0.733 (0.747) | 0.990 | 0.986 |
| + emotion2vec base, blend both | 0.710 (0.704) | 0.713 | 0.733 (0.739) | 0.991 | 0.990 |
| emotion2vec base only (no wav2vec2) | 0.670 (0.670) | 0.670 | 0.679 (0.694) | 0.992 | 0.991 |
| + emotion2vec large | 0.694 (0.678) | 0.718 | 0.732 (0.742) | 0.988 | 0.979 |
| + emotion2vec large, blend both | 0.727 (0.720) | 0.752 | 0.737 (0.742) | 0.990 | 0.983 |
| emotion2vec large only | 0.695 (0.688) | 0.709 | 0.721 (0.730) | 0.989 | 0.989 |

\* Leaked for every emotion2vec row: emotion2vec+ seed was fine-tuned on EmoBox, which contains CREMA-D, RAVDESS
and MELD, and base/large are built from its pseudo-labels. The 0.99s say nothing about generalisation, and
the MELD gains may be partly in-domain. CMU-MOSEI is not in EmoBox, so it is the cleanest evidence here.

Paired speaker-bootstrap of the AUROC difference vs the rebuilt shipped model (2,000 draws):

| Variant | MOSEI test | MELD test | MELD non-cast |
|---|---|---|---|
| + e2v base | +0.034 [+0.014, +0.053] | +0.024 [+0.014, +0.037] | +0.026 [-0.010, +0.050] |
| + e2v base, blend both | +0.033 [-0.003, +0.070] | +0.040 [+0.024, +0.054] | +0.027 [-0.034, +0.074] |
| e2v base only | -0.020 [-0.079, +0.042] | +0.000 [-0.027, +0.023] | -0.016 |
| + e2v large | +0.033 [+0.012, +0.055] | +0.024 [+0.013, +0.034] | +0.033 [-0.002, +0.058] |
| + e2v large, blend both | +0.038 [+0.002, +0.074] | +0.057 [+0.040, +0.072] | +0.067 [-0.002, +0.120] |
| e2v large only | +0.022 [-0.029, +0.071] | +0.025 [+0.001, +0.048] | +0.024 |

emotion2vec's own zero-shot distress score (sum of angry/disgusted/fearful/sad) is weak: MELD 0.645, MOSEI 0.565.
The gain comes from combining its embedding with wav2vec2 in our heads, not from its classifier.

## Longer context

Encoder window on the live path (shipped bundles, 40 stitched tuning calls, prior 0.25):

| Encoder window | Per-tick AUROC, baseline ready | All ticks | Tick p50 | Continue while distressed |
|---|---|---|---|---|
| 3 s (shipped) | 0.918 | 0.771 | 162 ms | 0.0% |
| 5 s | 0.896 | 0.747 | 252 ms | 0.0% |
| 8 s | 0.863 | 0.705 | 395 ms | 0.2% |

Stitched blocks last ~9 s, so long windows straddle state changes more often; real calls change state too, so
this is a fair warning even if exaggerated. No reason to lengthen the window.

Speaker history (`context.py`): a logistic on the current clip's distress plus mean / max / last distress of the
same speaker's earlier segments within the horizon, fitted on MOSEI calibration videos:

| Bundle | MOSEI now → +10 s / +20 s / +30 s history | MELD now → +20 s |
|---|---|---|
| Shipped | 0.699 → 0.720 / 0.725 / 0.724 | 0.670 → 0.671 |
| + e2v base | 0.733 → 0.750 / 0.752 / 0.753 | 0.694 → 0.703 |
| eGeMAPS light | 0.636 → 0.663 / 0.685 / 0.686 | 0.525 → 0.499 |

About +0.02 on single-speaker monologues, nothing on multi-party dialogue. MOSEI labels are partly video-level mood,
so this flatters history. The live tracker's EMA (smooth 0.35) already carries some of this; a slower trend term
would also delay the first protective action on a sudden outburst. Not worth it before the demo.

## Live path (ExpTracker, `stream.py`; 4 cloud vCPUs, no LLM running)

| Model | LibriSpeech neutral: calls handed off | Normal-mode share | Tick p50 / p95 |
|---|---|---|---|
| Shipped | 0 / 40 | 92.8% | 164 / 194 ms |
| + e2v base, blend both | 1 / 40 | 91.1% | 344 / 369 ms |
| e2v base only | 0 / 40 | 95.1% | 160 / 175 ms |
| + e2v large, blend both | 0 / 40 | 91.5% | 391 / 416 ms |

On the 40 stitched calls, + e2v base scores 0.995 (leaked, see above), with no false handoff before distress
(shipped 1/40) and 0.6% continue-while-distressed ticks (shipped 0%).

## Natural anger and the light backend

The eGeMAPS light backend is close to chance on natural anger (agitated AUROC 0.509 MELD, 0.648 MOSEI). Rehearsal 2
ran 88% of its ticks on it because Qwen held the CPU, which fits the missed live anger better than any weakness of
the wav2vec2 path. Keeping the wav2vec2 path running on the stage machine is worth more than any model change here.
"e2v base only" costs the same as wav2vec2 (encoder ~157 ms) and is no more accurate, so it is not a cheaper
substitute either.

## What adopting "+ emotion2vec" would take

1. Runtime: `funasr` + CPU torch (+ ~1.1 GB base / 1.9 GB large weights) on the Windows build, new pins in
   `requirements-windows.txt`, a second encoder in `EmoteTracker._infer`, and a new bundle format (the experiment's
   `ExpBundle`, columns, deltas, blend source). About a day including Windows setup and tests.
2. Latency: tick doubles (~1.1 s on the i5, over budget; unknown on the i7-13650HX with Qwen running). It needs
   threads split between the two encoders, or running emotion2vec every other tick, plus a stagebench run.
3. Evaluation: CREMA-D, RAVDESS and MELD numbers, the stitched calls and the locked holdout's CREMA-D/RAVDESS parts
   no longer measure generalisation for this model. The prior (0.25), handoff thresholds and supervisor rules would
   need re-checking on non-leaked data (MOSEI, LibriSpeech, team recordings).
4. The extra LibriSpeech false handoff suggests re-checking the prior on the LibriSpeech fit half.

## Reproduce

```
python -m air.emote.fetch model crema ravdess        # plus MELD test, MOSEI, LibriSpeech dev-clean as in the docs
python experiments/e2v/extract.py --size base large --corpus meld_test mosei crema ravdess crema_tel
python experiments/e2v/extract_base.py meld_test mosei crema ravdess crema_tel
python experiments/e2v/train_exp.py --sizes base      # then --sizes large --variants ...
python experiments/e2v/paired.py --other 'w2v2+e2v[base]'
python experiments/e2v/context.py --bundle shipped_repro --bundle 'w2v2+e2v[base]'
python experiments/e2v/stream.py calm|stitched [--bundle NAME] [--window 3|5|8] --out experiments/e2v/results/stream/NAME
```
Results JSON: `experiments/e2v/results/`.
