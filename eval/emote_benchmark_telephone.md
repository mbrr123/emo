# EMOTE under a telephone channel

**Data provenance.** Acted speech (CREMA-D test actors, RAVDESS) passed through a simulated channel. A stress test of the pretrained model and our heads, not real-world validation.

| Backend / corpus | Distress AUROC clean → telephone | Quiet-distress AUROC clean → telephone | False alarm @0.5 clean → telephone | Recall @0.5 clean → telephone | VAD miss, quiet distress clean → telephone | ECE clean → telephone |
|---|---|---|---|---|---|---|
| w2v2/crema_test | 0.911 → 0.894 | 0.934 → 0.909 | 0.266 → 0.282 | 0.912 → 0.894 | 0.010 → 0.028 | 0.039 → 0.023 |
| egemaps/crema_test | 0.836 → 0.815 | 0.852 → 0.830 | 0.436 → 0.431 | 0.874 → 0.849 | 0.010 → 0.028 | 0.035 → 0.024 |
| w2v2/ravdess | 0.723 → 0.702 | 0.628 → 0.622 | 0.752 → 0.846 | 0.922 → 0.932 | 0.000 → 0.000 | 0.226 → 0.242 |
| egemaps/ravdess | 0.658 → 0.620 | 0.578 → 0.584 | 0.329 → 0.640 | 0.566 → 0.823 | 0.000 → 0.000 | 0.132 → 0.065 |

Pretrained wav2vec2 alone on the same clips (no heads): crema -valence distress AUROC 0.602; crema A/D/V logistic distress AUROC 0.626; ravdess -valence distress AUROC 0.692; ravdess A/D/V logistic distress AUROC 0.763
