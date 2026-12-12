# EMOTE under a telephone channel

**Data provenance.** Acted speech (CREMA-D test actors, RAVDESS) passed through a simulated channel. A stress test of the pretrained model and our heads, not real-world validation.

| Backend / corpus | Distress AUROC clean → telephone | Quiet-distress AUROC clean → telephone | False alarm @0.5 clean → telephone | Recall @0.5 clean → telephone | VAD miss, quiet distress clean → telephone | ECE clean → telephone |
|---|---|---|---|---|---|---|
| w2v2/crema_test | 0.908 → 0.882 | 0.916 → 0.889 | 0.339 → 0.392 | 0.923 → 0.908 | 0.010 → 0.028 | 0.059 → 0.052 |
| egemaps/crema_test | 0.820 → 0.809 | 0.830 → 0.817 | 0.363 → 0.388 | 0.830 → 0.813 | 0.010 → 0.028 | 0.038 → 0.037 |
| w2v2/ravdess | 0.718 → 0.690 | 0.609 → 0.583 | 0.880 → 0.947 | 0.946 → 0.956 | 0.000 → 0.000 | 0.241 → 0.282 |
| egemaps/ravdess | 0.632 → 0.575 | 0.562 → 0.567 | 0.577 → 0.648 | 0.779 → 0.823 | 0.000 → 0.000 | 0.090 → 0.110 |

Pretrained wav2vec2 alone on the same clips (no heads): crema -valence distress AUROC 0.602; crema A/D/V logistic distress AUROC 0.599; ravdess -valence distress AUROC 0.692; ravdess A/D/V logistic distress AUROC 0.664
