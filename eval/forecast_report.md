# Forecaster as a fallback: with/without comparison

40 held-out stitched calls (3447 ticks) from CREMA-D test actors, never used to train EMOTE or fit the forecaster. EMOTE's recorded output is replayed through the safety controller.

- Observation model: fitted on 728 real EMOTE ticks from 13 CREMA-D calibration actors (stitched calls, live front end + EMOTE).
- Transition rates: prior (no real per-second call dynamics available).

## Does the forecaster change detection or protection?

| Set-up | EMOTE distress AUROC | distress_prob identical to off | Decisions identical to off | Distress blocks never protected | Median s to protect | Distress ticks left in normal | Calm ticks not normal (before first distress) | Handoff share |
|---|---|---|---|---|---|---|---|---|
| off | 0.936 | True | 100.0% | 0/209 | 0.5 | 0.0% | 93.9% | 85.4% |
| advisory | 0.936 | True | 100.0% | 0/209 | 0.5 | 0.0% | 93.9% | 85.4% |
| deescalate | 0.936 | True | 99.8% | 0/209 | 0.5 | 0.0% | 94.9% | 85.4% |
| crashing | 0.936 | True | 100.0% | 0/209 | 0.5 | 0.0% | 93.9% | 85.4% |

`off` = no forecaster. `advisory` = shipped default. `deescalate` = opt-in policy where a high forecast may also trigger de-escalation. `crashing` = a forecaster that raises every tick, behind the guard.

## Forecast quality (secondary)

Target: the true state is agitated or subdued distress at any time in the next h seconds. The stitched calls change state every ~9 s in random order, so this tests the filter, not real call dynamics.

| Method | Horizon | AUROC | Brier | ECE | Base rate |
|---|---|---|---|---|---|
| particle_filter | 5s | 0.636 | 0.224 | 0.209 | 0.79 |
| particle_filter | 15s | 0.640 | 0.136 | 0.154 | 0.92 |
| particle_filter | 30s | 0.633 | 0.097 | 0.118 | 0.94 |
| persistence | 5s | 0.711 | 0.176 | 0.123 | 0.79 |
| persistence | 15s | 0.705 | 0.161 | 0.224 | 0.92 |
| persistence | 30s | 0.725 | 0.160 | 0.245 | 0.94 |
| ewma | 5s | 0.646 | 0.194 | 0.146 | 0.79 |
| ewma | 15s | 0.668 | 0.153 | 0.197 | 0.92 |
| ewma | 30s | 0.676 | 0.146 | 0.200 | 0.94 |

## Held-out check of the fitted observation model

Real EMOTE output on test actors per true state vs the model fitted on calibration actors (KS statistic and Wasserstein distance; lower is closer).

| State | Ticks | Output | KS | Wasserstein | Mean real / model | SD real / model |
|---|---|---|---|---|---|---|
| calm | 324 | logit_distress | 0.039 | 0.084 | -0.55 / -0.48 | 1.19 / 1.15 |
| calm | 324 | arousal | 0.127 | 0.045 | -0.28 / -0.24 | 0.25 / 0.23 |
| agitated | 350 | logit_distress | 0.190 | 0.296 | 1.74 / 1.46 | 1.08 / 1.02 |
| agitated | 350 | arousal | 0.100 | 0.060 | -0.07 / -0.03 | 0.34 / 0.29 |
| subdued_distress | 247 | logit_distress | 0.050 | 0.202 | 2.11 / 1.99 | 1.51 / 1.13 |
| subdued_distress | 247 | arousal | 0.061 | 0.035 | -0.45 / -0.47 | 0.28 / 0.23 |
