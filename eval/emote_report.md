# EMOTE evaluation

**Data provenance.** Every number below is on acted speech (CREMA-D, RAVDESS) and, in the streaming section, on stitched acted clips. Acted and synthetic data are test evidence only and are not real-world validation; stitched calls are a stress test, not ground truth for state transitions. Domain accuracy on real collection calls is unmeasured.

CREMA-D split by actor: 294 train, 78 calibration, 18 test. RAVDESS (24 actors) is never trained on. 95% intervals are speaker-level bootstraps. Clips the front end's VAD hears as silence are excluded from the clip-level metrics and reported as VAD misses.

**MELD.** The heads are also trained on MELD's train split (Friends TV dialogue: natural, noisy, unscripted delivery; labels only, the transcript column is never read), with 15% of its dialogues used for calibration. MELD test is development data; MELD dev is locked. The six main cast members speak in every MELD split, so `meld_test` is not speaker-independent: `meld_test_noncast` (guest speakers only) is the honest cross-speaker number.

## Distress and state, clip level

| Model | Corpus | Distress AUROC | Quiet-distress AUROC | Agitated AUROC | State macro-F1 | Brier | ECE |
|---|---|---|---|---|---|---|---|
| eGeMAPS + baseline z (fallback, shipped) | crema_test | 0.820 (0.80–0.84) | 0.830 (0.79–0.86) | 0.810 | 0.645 | 0.164 | 0.038 |
| eGeMAPS + baseline z (fallback, shipped) | ravdess | 0.632 (0.59–0.68) | 0.562 (0.51–0.63) | 0.685 | 0.507 | 0.235 | 0.090 |
| eGeMAPS + baseline z (fallback, shipped) | meld_test | 0.647 (0.62–0.67) | 0.591 (0.55–0.63) | 0.673 | 0.419 | 0.191 | 0.020 |
| eGeMAPS + baseline z (fallback, shipped) | meld_test_noncast | 0.656 (0.57–0.76) | 0.632 (0.50–0.78) | 0.675 | 0.407 | 0.162 | 0.096 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | crema_test | 0.908 (0.89–0.92) | 0.916 (0.89–0.94) | 0.901 | 0.734 | 0.121 | 0.059 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | ravdess | 0.718 (0.67–0.77) | 0.609 (0.53–0.69) | 0.802 | 0.472 | 0.271 | 0.241 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | meld_test | 0.744 (0.72–0.77) | 0.732 (0.70–0.77) | 0.750 | 0.521 | 0.173 | 0.052 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | meld_test_noncast | 0.721 (0.65–0.81) | 0.751 (0.64–0.88) | 0.699 | 0.510 | 0.149 | 0.060 |

## Operating points (primary model)

| Corpus | Threshold | Distress recall | False alarm | Quiet-distress recall | Quiet-distress recall incl. VAD misses | Agitated recall |
|---|---|---|---|---|---|---|
| crema_test | 0.5 | 0.92 | 0.34 | 0.93 | 0.92 | 0.91 |
| crema_test | 0.7 | 0.77 | 0.14 | 0.80 | 0.79 | 0.75 |
| ravdess | 0.5 | 0.95 | 0.88 | 0.91 | 0.91 | 0.98 |
| ravdess | 0.7 | 0.89 | 0.65 | 0.80 | 0.80 | 0.96 |
| meld_test | 0.5 | 0.36 | 0.09 | 0.29 | 0.29 | 0.39 |
| meld_test | 0.7 | 0.19 | 0.03 | 0.14 | 0.14 | 0.21 |
| meld_test_noncast | 0.5 | 0.34 | 0.09 | 0.38 | 0.37 | 0.31 |
| meld_test_noncast | 0.7 | 0.23 | 0.04 | 0.21 | 0.20 | 0.24 |

VAD misses on CREMA-D test (share of clips with no speech detected): calm 0.0%, agitated 0.9%, subdued distress 1.0%.

## Confidence (primary model)

| Corpus | Confidence ECE | Coverage at confidence ≥ 0.4 | State accuracy, all | State accuracy, confident |
|---|---|---|---|---|
| crema_test | 0.039 | 1.00 | 0.734 | 0.735 |
| ravdess | 0.208 | 0.99 | 0.517 | 0.520 |
| meld_test | 0.024 | 1.00 | 0.739 | 0.740 |
| meld_test_noncast | 0.057 | 0.99 | 0.773 | 0.777 |

## Arousal and valence (CCC)

Targets are circumplex coordinates of the acted category (a proxy: neither corpus has rated dimensions). All clips, VAD misses included.

| Output | CREMA-D test arousal | CREMA-D test valence | RAVDESS arousal | RAVDESS valence |
|---|---|---|---|---|
| Pretrained wav2vec2, rescaled to −1..1 (shipped) | 0.30 | 0.24 | 0.71 | 0.15 |
| Linear rescale fitted on CREMA-D train (not shipped) | 0.41 | 0.26 | 0.68 | 0.15 |
| eGeMAPS LightGBM regressors (fallback) | 0.58 | 0.32 | 0.47 | 0.16 |

## Pretrained model benchmark (kept, domain accuracy unproven)

How much comes from the pretrained wav2vec2 alone. `-valence` and `arousal` use the network's raw output as the distress score with no fitting; `A/D/V logistic` is a 3-weight logistic regression on its outputs (CREMA-D train). Compare with the trained heads above. All acted speech: how it transfers to real phone calls is not measured yet.

| Score | CREMA-D test distress AUROC | CREMA-D quiet-distress AUROC | RAVDESS distress AUROC | RAVDESS quiet-distress AUROC |
|---|---|---|---|---|
| Pretrained −valence (zero-shot) | 0.664 | 0.686 | 0.728 | 0.591 |
| Pretrained arousal (zero-shot) | 0.455 | 0.246 | 0.727 | 0.554 |
| Pretrained A/D/V + logistic | 0.657 | 0.683 | 0.703 | 0.574 |
| Shipped heads (wav2vec2 + eGeMAPS + baseline) | 0.908 | 0.916 | 0.718 | 0.609 |

## Richer internal estimates (detailed states)

Behind the four public states EMOTE keeps a five-way estimate (calm, stressed, angry, distressed, resigned) in `EmoteState.detail`. It is for display and audit; the safety controller never reads it. Evasive and cooperative are not estimated: the voice alone cannot establish them. Labels are acted proxies (see `air/emote/labels.py`).

| Corpus | Macro-F1 | Balanced acc. | Recall calm | stressed | angry | distressed | resigned | Nests in coarse state |
|---|---|---|---|---|---|---|---|---|
| crema_test | 0.558 | 0.568 | 0.68 | 0.29 | 0.78 | 0.42 | 0.67 | 91.7% |
| ravdess | 0.338 | 0.419 | 0.24 | 0.71 | 0.95 | 0.19 | 0.00 | 83.7% |
| meld_test | 0.408 | 0.395 | 0.88 | 0.02 | 0.48 | 0.20 | n/a | 92.8% |
| meld_test_noncast | 0.417 | 0.400 | 0.89 | 0.00 | 0.41 | 0.29 | n/a | 94.1% |
