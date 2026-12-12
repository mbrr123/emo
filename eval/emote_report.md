# EMOTE evaluation

**Data provenance.** Every number below is on acted speech (CREMA-D, RAVDESS) and, in the streaming section, on stitched acted clips. Acted and synthetic data are test evidence only and are not real-world validation; stitched calls are a stress test, not ground truth for state transitions. Domain accuracy on real collection calls is unmeasured.

CREMA-D split by actor: 59 train, 14 calibration, 18 test. RAVDESS (24 actors) is never trained on. 95% intervals are speaker-level bootstraps. Clips the front end's VAD hears as silence are excluded from the clip-level metrics and reported as VAD misses.

## Distress and state, clip level

| Model | Corpus | Distress AUROC | Quiet-distress AUROC | Agitated AUROC | State macro-F1 | Brier | ECE |
|---|---|---|---|---|---|---|---|
| eGeMAPS only | crema_test | 0.807 (0.77–0.84) | 0.834 (0.80–0.87) | 0.783 | 0.656 | 0.169 | 0.049 |
| eGeMAPS only | ravdess | 0.415 (0.37–0.45) | 0.523 (0.46–0.58) | 0.332 | 0.446 | 0.361 | 0.336 |
| eGeMAPS + baseline z (fallback, shipped) | crema_test | 0.841 (0.81–0.87) | 0.854 (0.82–0.89) | 0.829 | 0.705 | 0.155 | 0.045 |
| eGeMAPS + baseline z (fallback, shipped) | ravdess | 0.524 (0.48–0.56) | 0.566 (0.52–0.62) | 0.491 | 0.495 | 0.286 | 0.175 |
| wav2vec2 only | crema_test | 0.918 (0.89–0.94) | 0.920 (0.89–0.94) | 0.917 | 0.754 | 0.111 | 0.036 |
| wav2vec2 only | ravdess | 0.734 (0.68–0.79) | 0.599 (0.52–0.68) | 0.837 | 0.362 | 0.313 | 0.318 |
| wav2vec2 + eGeMAPS + baseline z | crema_test | 0.925 (0.90–0.95) | 0.931 (0.90–0.96) | 0.920 | 0.762 | 0.105 | 0.036 |
| wav2vec2 + eGeMAPS + baseline z | ravdess | 0.675 (0.63–0.72) | 0.606 (0.55–0.67) | 0.727 | 0.460 | 0.323 | 0.313 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | crema_test | 0.931 (0.91–0.95) | 0.939 (0.91–0.96) | 0.923 | 0.773 | 0.101 | 0.035 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | ravdess | 0.677 (0.63–0.73) | 0.618 (0.56–0.68) | 0.722 | 0.506 | 0.305 | 0.284 |

## Operating points (primary model)

| Corpus | Threshold | Distress recall | False alarm | Quiet-distress recall | Quiet-distress recall incl. VAD misses | Agitated recall |
|---|---|---|---|---|---|---|
| crema_test | 0.5 | 0.88 | 0.18 | 0.89 | 0.88 | 0.87 |
| crema_test | 0.7 | 0.86 | 0.17 | 0.88 | 0.87 | 0.85 |
| ravdess | 0.5 | 0.93 | 0.79 | 0.89 | 0.89 | 0.96 |
| ravdess | 0.7 | 0.93 | 0.77 | 0.88 | 0.88 | 0.96 |

VAD misses on CREMA-D test (share of clips with no speech detected): calm 0.0%, agitated 0.9%, subdued distress 1.0%.

## Confidence (primary model)

| Corpus | Confidence ECE | Coverage at confidence ≥ 0.4 | State accuracy, all | State accuracy, confident |
|---|---|---|---|---|
| crema_test | 0.028 | 1.00 | 0.775 | 0.775 |
| ravdess | 0.221 | 1.00 | 0.538 | 0.538 |

## Arousal and valence (CCC)

Targets are circumplex coordinates of the acted category (a proxy: neither corpus has rated dimensions). All clips, VAD misses included.

| Output | CREMA-D test arousal | CREMA-D test valence | RAVDESS arousal | RAVDESS valence |
|---|---|---|---|---|
| Pretrained wav2vec2, rescaled to −1..1 (shipped) | 0.30 | 0.24 | 0.73 | 0.16 |
| Linear rescale fitted on CREMA-D train (not shipped) | 0.57 | 0.31 | 0.50 | 0.20 |
| eGeMAPS LightGBM regressors (fallback) | 0.59 | 0.37 | 0.61 | 0.17 |

## Pretrained model benchmark (kept, domain accuracy unproven)

How much comes from the pretrained wav2vec2 alone. `-valence` and `arousal` use the network's raw output as the distress score with no fitting; `A/D/V logistic` is a 3-weight logistic regression on its outputs (CREMA-D train). Compare with the trained heads above. All acted speech: how it transfers to real phone calls is not measured yet.

| Score | CREMA-D test distress AUROC | CREMA-D quiet-distress AUROC | RAVDESS distress AUROC | RAVDESS quiet-distress AUROC |
|---|---|---|---|---|
| Pretrained −valence (zero-shot) | 0.664 | 0.686 | 0.736 | 0.618 |
| Pretrained arousal (zero-shot) | 0.455 | 0.246 | 0.724 | 0.539 |
| Pretrained A/D/V + logistic | 0.689 | 0.717 | 0.788 | 0.672 |
| Shipped heads (wav2vec2 + eGeMAPS + baseline) | 0.931 | 0.939 | 0.677 | 0.618 |

## Richer internal estimates (detailed states)

Behind the four public states EMOTE keeps a five-way estimate (calm, stressed, angry, distressed, resigned) in `EmoteState.detail`. It is for display and audit; the safety controller never reads it. Evasive and cooperative are not estimated: the voice alone cannot establish them. Labels are acted proxies (see `air/emote/labels.py`).

| Corpus | Macro-F1 | Balanced acc. | Recall calm | stressed | angry | distressed | resigned | Nests in coarse state |
|---|---|---|---|---|---|---|---|---|
| crema_test | 0.581 | 0.578 | 0.84 | 0.19 | 0.78 | 0.51 | 0.57 | 93.3% |
| ravdess | 0.452 | 0.527 | 0.31 | 0.70 | 0.99 | 0.18 | 0.46 | 87.9% |
