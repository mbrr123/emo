# Forecaster benchmark: persistence vs HMM vs adaptive particle filter

**Data provenance.** Stitched acted clips (CREMA-D test actors; the locked final-test actors are never used). We chose the block order and the caller speeds, so these calls test whether each method can track and learn the dynamics it is given. Nothing here validates the dynamics on real borrower calls.

- Observation model: fitted on 912 real EMOTE ticks from 13 CREMA-D calibration actors (stitched calls, live front end + EMOTE).
- Transition rates: prior (no real per-second call dynamics available). Adaptive filter: Gamma prior per rate, shape 0.5, 1000 particles, conjugate rejuvenation every step.

Methods: `persistence` = EMOTE's current distress_prob for every horizon; `ewma` = smoothed level + trend; `hmm_forward` = exact forward filter, fixed population rates; `fixed_pf` = the previous particle filter (one rate multiplier per call, jittered); `adaptive_pf` = particles carry their own six rates, learned from their own state path (conjugate Gamma posterior, redrawn every step); `blend` = speaker-grouped 5-fold logistic regression on persistence, HMM and adaptive PF (trained on the `any` target).

Sets: `tuning` = the 40 tuning calls (test actors, random 3-clip blocks, every caller has the same dynamics); `speeds` = 45 calls from the same test actors with slow / medium / fast callers; `speeds_calib_actors` = 45 speed calls from the 13 calibration actors (the observation model was fitted on these actors' random-block calls), an independent replicate. The adaptive filter's design was changed after its first version failed on `speeds`; its settings were then checked on `speeds_calib_actors`, not tuned on `speeds`.

Targets: `any` = distress at some time in the next h s (mostly decided by the current state); `onset` = the caller has been calm for the whole 5 s window and a distress episode starts within h s (the actual forecasting question; persistence has no information about it beyond EMOTE noise).

## tuning calls (40 calls, 3447 ticks)

| Method | any 5s AUROC | any 15s AUROC | any 30s AUROC | onset 5s AUROC | onset 15s AUROC | onset 30s AUROC | any 15s Brier | onset 15s Brier | ms/tick |
|---|---|---|---|---|---|---|---|---|---|
| persistence | 0.674 | 0.678 | 0.681 | 0.586 | 0.610 | 0.582 | 0.287 | 0.443 | 0.00 |
| ewma | 0.604 | 0.630 | 0.643 | 0.516 | 0.560 | 0.548 | 0.259 | 0.397 | 0.00 |
| hmm_forward | 0.594 | 0.610 | 0.628 | 0.535 | 0.573 | 0.550 | 0.182 | 0.332 | 0.02 |
| fixed_pf | 0.600 | 0.542 | 0.524 | 0.550 | 0.449 | 0.434 | 0.092 | 0.234 | 0.30 |
| adaptive_pf | 0.664 | 0.615 | 0.569 | 0.569 | 0.463 | 0.408 | 0.133 | 0.232 | 0.23 |
| blend | 0.686 | 0.657 | 0.658 | 0.592 | 0.661 | 0.640 | 0.076 | 0.176 | nan |

Base rates: any_5s 0.79, any_15s 0.91, any_30s 0.93, onset_5s 0.60, onset_15s 0.77, onset_30s 0.79

AUROC difference, 95 % speaker-bootstrap interval:

- adaptive_pf-persistence any_15s: [-0.095, -0.020]
- adaptive_pf-persistence onset_15s: [-0.264, -0.054]
- adaptive_pf-hmm_forward any_15s: [-0.050, +0.089]
- adaptive_pf-hmm_forward onset_15s: [-0.238, +0.007]

### Does the forecast change HAMILTON's action?

EMOTE's recorded output replayed through the safety controller and HAMILTON, with no forecast attached vs each forecaster attached (as in the live pipeline). The controller ignores the forecast (advisory). HAMILTON's ranker is run with its previous `forecast_rise` weights (continue -2.0, slow down 1.5, restructuring 0.5, handoff 1.0) to measure what reading the forecast would change. Because it gave no protection gain, the shipped weights are 0 (`config/hamilton.yaml`): the forecast is display-only for HAMILTON.

| Forecast | Executed action differs from none | Proposed differs | Continue while distressed | Median s to protect | Handoff before any distress | Calm intro: continue | Restructuring share | Switches/min |
|---|---|---|---|---|---|---|---|---|
| none | 0.0% | 0.0% | 0.0% | 0.0 | 2% | 12.1% | 4.2% | 2.2 |
| hmm_forward | 2.1% | 2.1% | 0.0% | 0.0 | 2% | 11.2% | 2.4% | 1.9 |
| adaptive_pf | 2.3% | 2.3% | 0.0% | 0.0 | 2% | 7.8% | 2.6% | 2.0 |

## speeds calls (45 calls, 10155 ticks)

| Method | any 5s AUROC | any 15s AUROC | any 30s AUROC | onset 5s AUROC | onset 15s AUROC | onset 30s AUROC | any 15s Brier | onset 15s Brier | ms/tick |
|---|---|---|---|---|---|---|---|---|---|
| persistence | 0.776 | 0.730 | 0.706 | 0.498 | 0.486 | 0.493 | 0.232 | 0.218 | 0.00 |
| ewma | 0.758 | 0.704 | 0.667 | 0.493 | 0.478 | 0.477 | 0.238 | 0.245 | 0.00 |
| hmm_forward | 0.784 | 0.753 | 0.733 | 0.528 | 0.527 | 0.530 | 0.218 | 0.257 | 0.02 |
| fixed_pf | 0.511 | 0.471 | 0.449 | 0.390 | 0.370 | 0.373 | 0.435 | 0.665 | 0.30 |
| adaptive_pf | 0.795 | 0.768 | 0.746 | 0.560 | 0.607 | 0.612 | 0.202 | 0.258 | 0.27 |
| blend | 0.796 | 0.774 | 0.756 | 0.562 | 0.601 | 0.593 | 0.193 | 0.222 | nan |

Base rates: any_5s 0.42, any_15s 0.54, any_30s 0.63, onset_5s 0.12, onset_15s 0.26, onset_30s 0.40

AUROC difference, 95 % speaker-bootstrap interval:

- adaptive_pf-persistence any_15s: [-0.003, +0.067]
- adaptive_pf-persistence onset_15s: [+0.050, +0.178]
- adaptive_pf-hmm_forward any_15s: [-0.023, +0.044]
- adaptive_pf-hmm_forward onset_15s: [+0.015, +0.134]

### Does the adaptive filter learn each caller's speed?

Escalation rate the filter has learned (exits from calm per minute, posterior mean), median [IQR] over calls, against the rate the calls were generated with.

| Caller speed | True /min | after 60 s | after 120 s | end of call |
|---|---|---|---|---|
| slow | 0.80 | 1.29 [1.17, 2.00] | 0.92 [0.80, 2.42] | 1.35 [0.79, 2.43] |
| medium | 2.40 | 2.76 [1.32, 3.13] | 2.50 [1.79, 3.76] | 3.01 [1.84, 3.69] |
| fast | 7.50 | 2.46 [1.84, 3.44] | 3.12 [2.26, 3.84] | 3.66 [3.22, 4.57] |

Spearman correlation of learned vs true rate: 60s rho=0.44 (p=0.00541, n=39), 120s rho=0.46 (p=0.00136, n=45), end rho=0.63 (p=3.75e-06, n=45)

Onset AUROC at 15 s by caller speed:

| Method | slow | medium | fast |
|---|---|---|---|
| persistence | 0.495 | 0.489 | 0.341 |
| ewma | 0.494 | 0.470 | 0.345 |
| hmm_forward | 0.512 | 0.492 | 0.333 |
| fixed_pf | 0.404 | 0.437 | 0.409 |
| adaptive_pf | 0.584 | 0.509 | 0.240 |
| blend | 0.587 | 0.513 | 0.248 |

### Does the forecast change HAMILTON's action?

EMOTE's recorded output replayed through the safety controller and HAMILTON, with no forecast attached vs each forecaster attached (as in the live pipeline). The controller ignores the forecast (advisory). HAMILTON's ranker is run with its previous `forecast_rise` weights (continue -2.0, slow down 1.5, restructuring 0.5, handoff 1.0) to measure what reading the forecast would change. Because it gave no protection gain, the shipped weights are 0 (`config/hamilton.yaml`): the forecast is display-only for HAMILTON.

| Forecast | Executed action differs from none | Proposed differs | Continue while distressed | Median s to protect | Handoff before any distress | Calm intro: continue | Restructuring share | Switches/min |
|---|---|---|---|---|---|---|---|---|
| none | 0.0% | 0.0% | 0.1% | 0.0 | 9% | 6.9% | 7.1% | 2.2 |
| hmm_forward | 2.4% | 2.4% | 0.0% | 0.0 | 9% | 5.8% | 6.0% | 1.8 |
| adaptive_pf | 3.8% | 3.8% | 0.0% | 0.0 | 9% | 4.2% | 4.2% | 1.7 |

## speeds_calib_actors calls (45 calls, 10655 ticks)

| Method | any 5s AUROC | any 15s AUROC | any 30s AUROC | onset 5s AUROC | onset 15s AUROC | onset 30s AUROC | any 15s Brier | onset 15s Brier | ms/tick |
|---|---|---|---|---|---|---|---|---|---|
| persistence | 0.756 | 0.731 | 0.713 | 0.520 | 0.525 | 0.525 | 0.224 | 0.174 | 0.00 |
| ewma | 0.748 | 0.717 | 0.682 | 0.531 | 0.533 | 0.510 | 0.223 | 0.197 | 0.00 |
| hmm_forward | 0.775 | 0.759 | 0.740 | 0.556 | 0.564 | 0.552 | 0.221 | 0.235 | 0.02 |
| fixed_pf | 0.542 | 0.519 | 0.514 | 0.430 | 0.435 | 0.446 | 0.488 | 0.712 | 0.31 |
| adaptive_pf | 0.775 | 0.745 | 0.706 | 0.554 | 0.555 | 0.544 | 0.218 | 0.268 | 0.26 |
| blend | 0.741 | 0.706 | 0.669 | 0.523 | 0.500 | 0.472 | 0.219 | 0.231 | nan |

Base rates: any_5s 0.38, any_15s 0.46, any_30s 0.53, onset_5s 0.09, onset_15s 0.19, onset_30s 0.28

AUROC difference, 95 % speaker-bootstrap interval:

- adaptive_pf-persistence any_15s: [-0.024, +0.058]
- adaptive_pf-persistence onset_15s: [-0.028, +0.094]
- adaptive_pf-hmm_forward any_15s: [-0.050, +0.029]
- adaptive_pf-hmm_forward onset_15s: [-0.058, +0.053]

### Does the adaptive filter learn each caller's speed?

Escalation rate the filter has learned (exits from calm per minute, posterior mean), median [IQR] over calls, against the rate the calls were generated with.

| Caller speed | True /min | after 60 s | after 120 s | end of call |
|---|---|---|---|---|
| slow | 0.80 | 1.42 [1.37, 2.47] | 1.36 [1.04, 1.95] | 1.10 [0.81, 2.17] |
| medium | 2.40 | 2.73 [1.59, 3.53] | 2.46 [2.14, 3.37] | 2.40 [1.90, 3.03] |
| fast | 7.50 | 2.11 [1.53, 2.68] | 3.23 [2.89, 3.84] | 3.56 [2.87, 4.17] |

Spearman correlation of learned vs true rate: 60s rho=0.21 (p=0.177, n=43), 120s rho=0.53 (p=0.000168, n=45), end rho=0.56 (p=5.52e-05, n=45)

Onset AUROC at 15 s by caller speed:

| Method | slow | medium | fast |
|---|---|---|---|
| persistence | 0.578 | 0.484 | 0.613 |
| ewma | 0.587 | 0.485 | 0.658 |
| hmm_forward | 0.589 | 0.497 | 0.654 |
| fixed_pf | 0.557 | 0.443 | 0.550 |
| adaptive_pf | 0.545 | 0.389 | 0.383 |
| blend | 0.523 | 0.421 | 0.570 |

### Does the forecast change HAMILTON's action?

EMOTE's recorded output replayed through the safety controller and HAMILTON, with no forecast attached vs each forecaster attached (as in the live pipeline). The controller ignores the forecast (advisory). HAMILTON's ranker is run with its previous `forecast_rise` weights (continue -2.0, slow down 1.5, restructuring 0.5, handoff 1.0) to measure what reading the forecast would change. Because it gave no protection gain, the shipped weights are 0 (`config/hamilton.yaml`): the forecast is display-only for HAMILTON.

| Forecast | Executed action differs from none | Proposed differs | Continue while distressed | Median s to protect | Handoff before any distress | Calm intro: continue | Restructuring share | Switches/min |
|---|---|---|---|---|---|---|---|---|
| none | 0.0% | 0.0% | 0.0% | 0.0 | 2% | 10.1% | 6.6% | 2.4 |
| hmm_forward | 3.0% | 3.0% | 0.0% | 0.0 | 2% | 9.5% | 5.4% | 1.7 |
| adaptive_pf | 4.3% | 4.3% | 0.0% | 0.0 | 2% | 4.1% | 3.6% | 1.5 |

