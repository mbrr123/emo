# EMOTE evaluation

**Data provenance.** Every number below is on acted speech (CREMA-D, RAVDESS) and, in the streaming section, on stitched acted clips. Acted and synthetic data are test evidence only and are not real-world validation; stitched calls are a stress test, not ground truth for state transitions. Domain accuracy on real collection calls is unmeasured.

CREMA-D split by actor: 51 train, 14 calibration, 18 test. RAVDESS (24 actors) is never trained on. 95% intervals are speaker-level bootstraps. Clips the front end's VAD hears as silence are excluded from the clip-level metrics and reported as VAD misses.

## Distress and state, clip level

| Model | Corpus | Distress AUROC | Quiet-distress AUROC | Agitated AUROC | State macro-F1 | Brier | ECE |
|---|---|---|---|---|---|---|---|
| eGeMAPS only | crema_test | 0.800 (0.77–0.83) | 0.841 (0.80–0.88) | 0.765 | 0.655 | 0.174 | 0.063 |
| eGeMAPS only | ravdess | 0.421 (0.37–0.48) | 0.507 (0.43–0.58) | 0.355 | 0.444 | 0.337 | 0.279 |
| eGeMAPS + baseline z (fallback, shipped) | crema_test | 0.832 (0.80–0.86) | 0.850 (0.81–0.88) | 0.816 | 0.687 | 0.160 | 0.041 |
| eGeMAPS + baseline z (fallback, shipped) | ravdess | 0.552 (0.50–0.62) | 0.539 (0.46–0.62) | 0.562 | 0.513 | 0.273 | 0.162 |
| wav2vec2 only | crema_test | 0.888 (0.87–0.91) | 0.907 (0.88–0.93) | 0.871 | 0.735 | 0.128 | 0.030 |
| wav2vec2 only | ravdess | 0.758 (0.70–0.82) | 0.605 (0.52–0.70) | 0.875 | 0.315 | 0.319 | 0.328 |
| wav2vec2 + eGeMAPS + baseline z | crema_test | 0.904 (0.88–0.92) | 0.926 (0.90–0.95) | 0.885 | 0.756 | 0.119 | 0.026 |
| wav2vec2 + eGeMAPS + baseline z | ravdess | 0.721 (0.67–0.77) | 0.617 (0.54–0.69) | 0.801 | 0.389 | 0.318 | 0.315 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | crema_test | 0.915 (0.89–0.93) | 0.935 (0.91–0.95) | 0.897 | 0.756 | 0.111 | 0.032 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | ravdess | 0.724 (0.67–0.78) | 0.617 (0.53–0.70) | 0.806 | 0.433 | 0.303 | 0.300 |

## Operating points (primary model)

| Corpus | Threshold | Distress recall | False alarm | Quiet-distress recall | Quiet-distress recall incl. VAD misses | Agitated recall |
|---|---|---|---|---|---|---|
| crema_test | 0.5 | 0.92 | 0.27 | 0.95 | 0.94 | 0.89 |
| crema_test | 0.7 | 0.81 | 0.16 | 0.85 | 0.84 | 0.77 |
| ravdess | 0.5 | 0.94 | 0.91 | 0.91 | 0.91 | 0.97 |
| ravdess | 0.7 | 0.91 | 0.74 | 0.86 | 0.86 | 0.95 |

VAD misses on CREMA-D test (share of clips with no speech detected): calm 0.0%, agitated 0.9%, subdued distress 1.0%.

## Confidence (primary model)

| Corpus | Confidence ECE | Coverage at confidence ≥ 0.4 | State accuracy, all | State accuracy, confident |
|---|---|---|---|---|
| crema_test | 0.025 | 0.98 | 0.758 | 0.769 |
| ravdess | 0.293 | 0.97 | 0.482 | 0.483 |

## Arousal and valence (CCC)

Targets are circumplex coordinates of the acted category (a proxy: neither corpus has rated dimensions). All clips, VAD misses included.

| Output | CREMA-D test arousal | CREMA-D test valence | RAVDESS arousal | RAVDESS valence |
|---|---|---|---|---|
| Pretrained wav2vec2, rescaled to −1..1 (shipped) | 0.30 | 0.24 | 0.71 | 0.15 |
| Linear rescale fitted on CREMA-D train (not shipped) | 0.55 | 0.31 | 0.51 | 0.21 |
| eGeMAPS LightGBM regressors (fallback) | 0.59 | 0.35 | 0.54 | 0.18 |

## Pretrained model benchmark (kept, domain accuracy unproven)

How much comes from the pretrained wav2vec2 alone. `-valence` and `arousal` use the network's raw output as the distress score with no fitting; `A/D/V logistic` is a 3-weight logistic regression on its outputs (CREMA-D train). Compare with the trained heads above. All acted speech: how it transfers to real phone calls is not measured yet.

| Score | CREMA-D test distress AUROC | CREMA-D quiet-distress AUROC | RAVDESS distress AUROC | RAVDESS quiet-distress AUROC |
|---|---|---|---|---|
| Pretrained −valence (zero-shot) | 0.664 | 0.686 | 0.728 | 0.591 |
| Pretrained arousal (zero-shot) | 0.455 | 0.246 | 0.727 | 0.554 |
| Pretrained A/D/V + logistic | 0.693 | 0.748 | 0.775 | 0.662 |
| Shipped heads (wav2vec2 + eGeMAPS + baseline) | 0.915 | 0.935 | 0.724 | 0.617 |

## Richer internal estimates (detailed states)

Behind the four public states EMOTE keeps a five-way estimate (calm, stressed, angry, distressed, resigned) in `EmoteState.detail`. It is for display and audit; the safety controller never reads it. Evasive and cooperative are not estimated: the voice alone cannot establish them. Labels are acted proxies (see `air/emote/labels.py`).

| Corpus | Macro-F1 | Balanced acc. | Recall calm | stressed | angry | distressed | resigned | Nests in coarse state |
|---|---|---|---|---|---|---|---|---|
| crema_test | 0.575 | 0.575 | 0.81 | 0.22 | 0.76 | 0.47 | 0.61 | 92.3% |
| ravdess | 0.392 | 0.456 | 0.29 | 0.66 | 0.99 | 0.17 | 0.17 | 87.3% |
