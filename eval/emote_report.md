# EMOTE evaluation

**Data provenance.** Every number below is on acted speech (CREMA-D, RAVDESS) and, in the streaming section, on stitched acted clips. Acted and synthetic data are test evidence only and are not real-world validation; stitched calls are a stress test, not ground truth for state transitions. Domain accuracy on real collection calls is unmeasured.

CREMA-D split by actor: 1028 train, 186 calibration, 18 test. RAVDESS (24 actors) is never trained on. 95% intervals are speaker-level bootstraps. Clips the front end's VAD hears as silence are excluded from the clip-level metrics and reported as VAD misses.

**CMU-MOSEI.** The heads are also trained on CMU-MOSEI (YouTube monologues: natural, varied microphones and rooms; one speaker per video; emotion intensities rated by annotators who also saw the video; transcripts never read). Videos are split ~65/15/20 into train / calibration / `mosei_test` (development data, speaker-independent). MELD is not trained on, so `meld_test` is an unseen natural-speech corpus here.

## Distress and state, clip level

| Model | Corpus | Distress AUROC | Quiet-distress AUROC | Agitated AUROC | State macro-F1 | Brier | ECE |
|---|---|---|---|---|---|---|---|
| eGeMAPS + baseline z (fallback, shipped) | crema_test | 0.836 (0.81–0.86) | 0.852 (0.81–0.88) | 0.821 | 0.677 | 0.157 | 0.035 |
| eGeMAPS + baseline z (fallback, shipped) | ravdess | 0.658 (0.61–0.71) | 0.578 (0.52–0.65) | 0.719 | 0.533 | 0.243 | 0.132 |
| eGeMAPS + baseline z (fallback, shipped) | meld_test | 0.525 (0.50–0.56) | 0.558 (0.50–0.60) | 0.509 | 0.321 | 0.238 | 0.167 |
| eGeMAPS + baseline z (fallback, shipped) | meld_test_noncast | 0.562 (0.47–0.67) | 0.559 (0.47–0.66) | 0.564 | 0.334 | 0.181 | 0.097 |
| eGeMAPS + baseline z (fallback, shipped) | mosei_test | 0.636 (0.56–0.71) | 0.618 (0.51–0.72) | 0.648 | 0.344 | 0.131 | 0.071 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | crema_test | 0.911 (0.89–0.93) | 0.934 (0.91–0.95) | 0.892 | 0.766 | 0.113 | 0.039 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | ravdess | 0.723 (0.67–0.77) | 0.628 (0.55–0.71) | 0.795 | 0.490 | 0.262 | 0.226 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | meld_test | 0.668 (0.64–0.70) | 0.701 (0.66–0.74) | 0.653 | 0.440 | 0.218 | 0.165 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | meld_test_noncast | 0.691 (0.62–0.79) | 0.748 (0.65–0.86) | 0.647 | 0.445 | 0.163 | 0.115 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | mosei_test | 0.699 (0.64–0.75) | 0.679 (0.60–0.75) | 0.712 | 0.366 | 0.127 | 0.085 |

## Operating points (primary model)

| Corpus | Threshold | Distress recall | False alarm | Quiet-distress recall | Quiet-distress recall incl. VAD misses | Agitated recall |
|---|---|---|---|---|---|---|
| crema_test | 0.5 | 0.91 | 0.27 | 0.93 | 0.92 | 0.90 |
| crema_test | 0.7 | 0.82 | 0.14 | 0.86 | 0.85 | 0.78 |
| ravdess | 0.5 | 0.92 | 0.75 | 0.88 | 0.88 | 0.96 |
| ravdess | 0.7 | 0.86 | 0.60 | 0.76 | 0.76 | 0.93 |
| meld_test | 0.5 | 0.27 | 0.10 | 0.26 | 0.26 | 0.27 |
| meld_test | 0.7 | 0.18 | 0.06 | 0.18 | 0.18 | 0.19 |
| meld_test_noncast | 0.5 | 0.23 | 0.08 | 0.24 | 0.23 | 0.22 |
| meld_test_noncast | 0.7 | 0.22 | 0.05 | 0.24 | 0.23 | 0.20 |
| mosei_test | 0.5 | 0.10 | 0.05 | 0.11 | 0.11 | 0.10 |
| mosei_test | 0.7 | 0.06 | 0.02 | 0.06 | 0.06 | 0.06 |

VAD misses on CREMA-D test (share of clips with no speech detected): calm 0.0%, agitated 0.9%, subdued distress 1.0%.

## Confidence (primary model)

| Corpus | Confidence ECE | Coverage at confidence ≥ 0.4 | State accuracy, all | State accuracy, confident |
|---|---|---|---|---|
| crema_test | 0.033 | 0.98 | 0.767 | 0.772 |
| ravdess | 0.239 | 0.98 | 0.525 | 0.530 |
| meld_test | 0.133 | 0.99 | 0.714 | 0.717 |
| meld_test_noncast | 0.070 | 0.99 | 0.776 | 0.780 |
| mosei_test | 0.042 | 1.00 | 0.833 | 0.835 |

## Arousal and valence (CCC)

Targets are circumplex coordinates of the acted category (a proxy: neither corpus has rated dimensions). All clips, VAD misses included.

| Output | CREMA-D test arousal | CREMA-D test valence | RAVDESS arousal | RAVDESS valence |
|---|---|---|---|---|
| Pretrained wav2vec2, rescaled to −1..1 (shipped) | 0.30 | 0.24 | 0.71 | 0.15 |
| Linear rescale fitted on CREMA-D train (not shipped) | 0.52 | 0.30 | 0.56 | 0.19 |
| eGeMAPS LightGBM regressors (fallback) | 0.59 | 0.34 | 0.55 | 0.15 |

## Pretrained model benchmark (kept, domain accuracy unproven)

How much comes from the pretrained wav2vec2 alone. `-valence` and `arousal` use the network's raw output as the distress score with no fitting; `A/D/V logistic` is a 3-weight logistic regression on its outputs (CREMA-D train). Compare with the trained heads above. All acted speech: how it transfers to real phone calls is not measured yet.

| Score | CREMA-D test distress AUROC | CREMA-D quiet-distress AUROC | RAVDESS distress AUROC | RAVDESS quiet-distress AUROC |
|---|---|---|---|---|
| Pretrained −valence (zero-shot) | 0.664 | 0.686 | 0.728 | 0.591 |
| Pretrained arousal (zero-shot) | 0.455 | 0.246 | 0.727 | 0.554 |
| Pretrained A/D/V + logistic | 0.691 | 0.774 | 0.757 | 0.659 |
| Shipped heads (wav2vec2 + eGeMAPS + baseline) | 0.911 | 0.934 | 0.723 | 0.628 |

## Richer internal estimates (detailed states)

Behind the four public states EMOTE keeps a five-way estimate (calm, stressed, angry, distressed, resigned) in `EmoteState.detail`. It is for display and audit; the safety controller never reads it. Evasive and cooperative are not estimated: the voice alone cannot establish them. Labels are acted proxies (see `air/emote/labels.py`).

| Corpus | Macro-F1 | Balanced acc. | Recall calm | stressed | angry | distressed | resigned | Nests in coarse state |
|---|---|---|---|---|---|---|---|---|
| crema_test | 0.585 | 0.586 | 0.78 | 0.28 | 0.78 | 0.47 | 0.62 | 91.9% |
| ravdess | 0.356 | 0.414 | 0.27 | 0.54 | 0.98 | 0.28 | 0.00 | 89.3% |
| meld_test | 0.268 | 0.319 | 0.92 | 0.02 | 0.20 | 0.13 | n/a | 95.9% |
| meld_test_noncast | 0.285 | 0.334 | 0.94 | 0.00 | 0.22 | 0.18 | n/a | 96.6% |
| mosei_test | 0.217 | 0.272 | 0.95 | 0.00 | 0.12 | 0.02 | n/a | 98.0% |
