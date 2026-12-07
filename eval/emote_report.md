# EMOTE evaluation

CREMA-D split by actor: 59 train, 14 calibration, 18 test. RAVDESS (24 actors) is never trained on. 95% intervals are speaker-level bootstraps. Clips the front end's VAD hears as silence are excluded from the clip-level metrics and reported as VAD misses.

## Distress and state, clip level

| Model | Corpus | Distress AUROC | Quiet-distress AUROC | Agitated AUROC | State macro-F1 | Brier | ECE |
|---|---|---|---|---|---|---|---|
| eGeMAPS only | crema_test | 0.776 (0.74–0.81) | 0.788 (0.74–0.83) | 0.768 | 0.632 | 0.187 | 0.059 |
| eGeMAPS only | ravdess | 0.462 (0.42–0.50) | 0.583 (0.54–0.62) | 0.370 | 0.415 | 0.313 | 0.231 |
| eGeMAPS + baseline z (fallback, shipped) | crema_test | 0.819 (0.79–0.84) | 0.817 (0.78–0.85) | 0.821 | 0.666 | 0.171 | 0.050 |
| eGeMAPS + baseline z (fallback, shipped) | ravdess | 0.584 (0.55–0.62) | 0.606 (0.56–0.65) | 0.567 | 0.450 | 0.285 | 0.223 |
| wav2vec2 only | crema_test | 0.919 (0.89–0.94) | 0.910 (0.88–0.94) | 0.925 | 0.741 | 0.112 | 0.041 |
| wav2vec2 only | ravdess | 0.751 (0.70–0.81) | 0.607 (0.53–0.69) | 0.858 | 0.376 | 0.299 | 0.303 |
| wav2vec2 + eGeMAPS + baseline z | crema_test | 0.923 (0.90–0.94) | 0.921 (0.89–0.95) | 0.924 | 0.740 | 0.106 | 0.031 |
| wav2vec2 + eGeMAPS + baseline z | ravdess | 0.707 (0.66–0.76) | 0.604 (0.53–0.68) | 0.784 | 0.446 | 0.305 | 0.299 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | crema_test | 0.925 (0.90–0.94) | 0.927 (0.90–0.95) | 0.923 | 0.755 | 0.106 | 0.029 |
| wav2vec2 + eGeMAPS + baseline z + wav2vec2 delta (primary, shipped) | ravdess | 0.729 (0.68–0.79) | 0.637 (0.56–0.71) | 0.799 | 0.513 | 0.281 | 0.265 |

## Operating points (primary model)

| Corpus | Threshold | Distress recall | False alarm | Quiet-distress recall | Quiet-distress recall incl. VAD misses | Agitated recall |
|---|---|---|---|---|---|---|
| crema_test | 0.5 | 0.88 | 0.20 | 0.87 | 0.67 | 0.89 |
| crema_test | 0.7 | 0.83 | 0.16 | 0.82 | 0.63 | 0.84 |
| ravdess | 0.5 | 0.93 | 0.77 | 0.88 | 0.88 | 0.97 |
| ravdess | 0.7 | 0.91 | 0.70 | 0.84 | 0.84 | 0.95 |

VAD misses on CREMA-D test (share of clips with no speech detected): calm 2.8%, agitated 3.6%, subdued distress 23.3%.

## Confidence (primary model)

| Corpus | Confidence ECE | Coverage at confidence ≥ 0.4 | State accuracy, all | State accuracy, confident |
|---|---|---|---|---|
| crema_test | 0.021 | 0.98 | 0.761 | 0.766 |
| ravdess | 0.181 | 0.97 | 0.549 | 0.558 |

## Arousal and valence (CCC)

Targets are circumplex coordinates of the acted category (a proxy: neither corpus has rated dimensions). All clips, VAD misses included.

| Output | CREMA-D test arousal | CREMA-D test valence | RAVDESS arousal | RAVDESS valence |
|---|---|---|---|---|
| Pretrained wav2vec2, rescaled to −1..1 (shipped) | 0.30 | 0.24 | 0.73 | 0.16 |
| Linear rescale fitted on CREMA-D train (not shipped) | 0.57 | 0.31 | 0.50 | 0.20 |
| eGeMAPS LightGBM regressors (fallback) | 0.56 | 0.34 | 0.45 | 0.13 |

## Streaming: stitched calls through the live path

20 calls from CREMA-D test actors, each four neutral clips then up to 6 three-clip blocks of one state. FrontEnd → EmoteTracker every second, with the live adaptive baseline. Scored on ticks whose whole 5 s window is inside one block, after the baseline is ready. CPU: 4 cores (cloud container).

| Backend | Distress AUROC / tick | Quiet-distress AUROC | Agitated AUROC | Uncertain share | Front end p95 ms | EMOTE p95 ms | Total p50 ms | Total p95 ms | Max ms |
|---|---|---|---|---|---|---|---|---|---|
| w2v2 | 0.906 | 0.915 | 0.898 | 0.05 | 76 | 623 | 343 | 695 | 952 |
| egemaps | 0.782 | 0.779 | 0.785 | 0.16 | 69 | 10 | 55 | 77 | 111 |
