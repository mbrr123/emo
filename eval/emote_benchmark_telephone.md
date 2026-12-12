# EMOTE under a telephone channel

**Data provenance.** Acted speech (CREMA-D test actors, RAVDESS) passed through a simulated channel. A stress test of the pretrained model and our heads, not real-world validation.

| Backend / corpus | Distress AUROC clean → telephone | Quiet-distress AUROC clean → telephone | False alarm @0.5 clean → telephone | Recall @0.5 clean → telephone | VAD miss, quiet distress clean → telephone | ECE clean → telephone |
|---|---|---|---|---|---|---|
| w2v2/crema_test | 0.931 → 0.881 | 0.939 → 0.898 | 0.180 → 0.261 | 0.875 → 0.842 | 0.010 → 0.028 | 0.035 → 0.042 |
| egemaps/crema_test | 0.841 → 0.773 | 0.854 → 0.819 | 0.425 → 0.265 | 0.881 → 0.692 | 0.010 → 0.028 | 0.045 → 0.090 |
| w2v2/ravdess | 0.677 → 0.626 | 0.618 → 0.627 | 0.787 → 0.835 | 0.929 → 0.923 | 0.000 → 0.000 | 0.284 → 0.278 |
| egemaps/ravdess | 0.524 → 0.490 | 0.566 → 0.582 | 0.810 → 0.701 | 0.914 → 0.762 | 0.000 → 0.000 | 0.175 → 0.186 |
