# False alarms on neutral speech

**Data provenance.** LibriSpeech dev-clean (read audiobook speech, CC BY 4.0) stitched into one call per speaker. Public-corpus check of false alarms on neutral speech; not real call data.

Every tick is calm, so anything but normal mode is a false alarm. `fit` = the speakers the prior was chosen on; `check` = the other half.

| distress_prior | Half | Calls | Normal share | De-escalate share | Calls handed off | Distress median | Distress p90 | Ticks ≥ 0.4 | Ticks ≥ 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| 0.15 | fit | 12 | 100.0% | 0.0% | 0% | 0.01 | 0.08 | 0.0% | 0.0% |
| 0.15 | check | 12 | 97.2% | 2.8% | 0% | 0.02 | 0.13 | 0.5% | 0.0% |
| 0.25 | fit | 12 | 98.7% | 1.3% | 0% | 0.02 | 0.13 | 0.2% | 0.0% |
| 0.25 | check | 12 | 89.4% | 10.6% | 0% | 0.04 | 0.21 | 2.2% | 0.0% |
| 0.35 | fit | 12 | 93.7% | 6.3% | 0% | 0.04 | 0.18 | 1.1% | 0.0% |
| 0.35 | check | 12 | 86.8% | 13.2% | 0% | 0.07 | 0.28 | 4.6% | 0.0% |

Chosen on the fit half: distress_prior = 0.35. A lower prior also lowers sensitivity to real distress, so check it against the decision report before shipping it.
