# EMOTE under a clean channel

**Data provenance.** Acted speech (CREMA-D test actors, RAVDESS) as recorded (MELD: real TV dialogue). A stress test of the pretrained model and our heads, not real-world validation.

| Backend / corpus | Distress AUROC clean → clean | Quiet-distress AUROC clean → clean | False alarm @0.5 clean → clean | Recall @0.5 clean → clean | VAD miss, quiet distress clean → clean | ECE clean → clean |
|---|---|---|---|---|---|---|
| w2v2/meld | 0.668 | 0.701 | 0.095 | 0.265 | 0.019 | 0.165 |
| egemaps/meld | 0.525 | 0.558 | 0.071 | 0.065 | 0.019 | 0.167 |

Pretrained wav2vec2 alone on the same clips (no heads): meld -valence distress AUROC 0.669; meld A/D/V logistic distress AUROC 0.646
