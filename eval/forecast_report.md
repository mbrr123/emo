# Forecaster as a fallback: with/without comparison

**Data provenance.** Stitched acted clips (CREMA-D). A stress test of the forecaster and control loop: the block order is chosen by us, so these calls are not ground truth for real state transitions, and nothing here is real-world validation. Decision quality is reported separately in `decision_report.md`.

40 held-out stitched calls (3447 ticks) from CREMA-D test actors, never used to train EMOTE or fit the forecaster. EMOTE's recorded output is replayed through the safety controller.

- Observation model: fitted on 912 real EMOTE ticks from 13 CREMA-D calibration actors (stitched calls, live front end + EMOTE).
- Transition rates: prior (no real per-second call dynamics available).

## Does the forecaster change detection or protection?

| Set-up | EMOTE distress AUROC | distress_prob identical to off | Decisions identical to off | Distress blocks never protected | Median s to protect | Distress ticks left in normal | Calm ticks not normal (before first distress) | Handoff share |
|---|---|---|---|---|---|---|---|---|
| off | 0.918 | True | 100.0% | 0/209 | 0.5 | 1.2% | 71.4% | 54.7% |
| advisory | 0.918 | True | 100.0% | 0/209 | 0.5 | 1.2% | 71.4% | 54.7% |
| deescalate | 0.918 | True | 98.1% | 0/209 | 0.5 | 0.8% | 77.8% | 54.7% |
| crashing | 0.918 | True | 100.0% | 0/209 | 0.5 | 1.2% | 71.4% | 54.7% |

`off` = no forecaster. `advisory` = shipped default (adaptive particle filter + HMM cross-check). `deescalate` = opt-in policy where a high forecast may also trigger de-escalation. `crashing` = a forecaster that raises every tick, behind the guard.

## Forecast quality (secondary)

Target: the true state is agitated or subdued distress at any time in the next h seconds. The stitched calls change state every ~9 s in random order, so this tests the filter, not real call dynamics.

| Method | Horizon | AUROC | Brier | ECE | Base rate |
|---|---|---|---|---|---|
| adaptive_pf | 5s | 0.664 | 0.208 | 0.211 | 0.79 |
| adaptive_pf | 15s | 0.615 | 0.133 | 0.201 | 0.91 |
| adaptive_pf | 30s | 0.569 | 0.088 | 0.119 | 0.93 |
| particle_filter | 5s | 0.600 | 0.189 | 0.172 | 0.79 |
| particle_filter | 15s | 0.542 | 0.092 | 0.087 | 0.91 |
| particle_filter | 30s | 0.524 | 0.073 | 0.071 | 0.93 |
| persistence | 5s | 0.674 | 0.262 | 0.297 | 0.79 |
| persistence | 15s | 0.678 | 0.287 | 0.415 | 0.91 |
| persistence | 30s | 0.681 | 0.291 | 0.431 | 0.93 |
| ewma | 5s | 0.604 | 0.271 | 0.288 | 0.79 |
| ewma | 15s | 0.630 | 0.259 | 0.347 | 0.91 |
| ewma | 30s | 0.643 | 0.248 | 0.331 | 0.93 |

## Held-out check of the fitted observation model

Real EMOTE output on test actors per true state vs the model fitted on calibration actors (KS statistic and Wasserstein distance; lower is closer).

| State | Ticks | Output | KS | Wasserstein | Mean real / model | SD real / model |
|---|---|---|---|---|---|---|
| calm | 287 | logit_distress | 0.079 | 0.149 | -1.20 / -1.35 | 0.78 / 0.81 |
| calm | 287 | arousal | 0.140 | 0.045 | -0.27 / -0.23 | 0.23 / 0.22 |
| agitated | 312 | logit_distress | 0.197 | 0.291 | 0.06 / -0.22 | 0.85 / 0.71 |
| agitated | 312 | arousal | 0.109 | 0.062 | -0.09 / -0.10 | 0.31 / 0.25 |
| subdued_distress | 227 | logit_distress | 0.080 | 0.210 | 0.77 / 0.56 | 0.97 / 0.89 |
| subdued_distress | 227 | arousal | 0.045 | 0.033 | -0.42 / -0.44 | 0.27 / 0.21 |
