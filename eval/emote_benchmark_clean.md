# EMOTE under a clean channel

**Data provenance.** Acted speech (CREMA-D test actors, RAVDESS) as recorded (MELD: real TV dialogue). A stress test of the pretrained model and our heads, not real-world validation.

| Backend / corpus | Distress AUROC clean → clean | Quiet-distress AUROC clean → clean | False alarm @0.5 clean → clean | Recall @0.5 clean → clean | VAD miss, quiet distress clean → clean | ECE clean → clean |
|---|---|---|---|---|---|---|
| w2v2/meld | 0.744 | 0.732 | 0.090 | 0.359 | 0.019 | 0.052 |
| egemaps/meld | 0.647 | 0.591 | 0.033 | 0.117 | 0.019 | 0.020 |

Pretrained wav2vec2 alone on the same clips (no heads): meld -valence distress AUROC 0.669; meld A/D/V logistic distress AUROC 0.665
