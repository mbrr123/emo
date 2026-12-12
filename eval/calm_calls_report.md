# False alarms on neutral speech

**Data provenance.** LibriSpeech dev-clean (read audiobook speech, CC BY 4.0) stitched into one call per speaker. Public-corpus check of false alarms on neutral speech; not real call data.

Every tick is calm, so anything but normal mode is a false alarm. `fit` = the speakers the prior was chosen on; `check` = the other half.

| distress_prior | Half | Calls | Normal share | De-escalate share | Calls handed off | Distress median | Distress p90 | Ticks ≥ 0.4 | Ticks ≥ 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| 0.15 | fit | 12 | 84.3% | 15.7% | 0% | 0.09 | 0.29 | 3.6% | 0.0% |
| 0.15 | check | 12 | 77.6% | 22.4% | 0% | 0.11 | 0.30 | 3.1% | 0.1% |
| 0.25 | fit | 12 | 57.8% | 37.0% | 17% | 0.15 | 0.42 | 11.4% | 0.7% |
| 0.25 | check | 12 | 59.2% | 36.8% | 8% | 0.19 | 0.43 | 12.2% | 0.3% |
| 0.4 | fit | 12 | 38.4% | 53.4% | 17% | 0.26 | 0.58 | 27.2% | 3.1% |
| 0.4 | check | 12 | 19.3% | 57.9% | 33% | 0.30 | 0.59 | 30.3% | 3.0% |

Chosen on the fit half: distress_prior = 0.15. A lower prior also lowers sensitivity to real distress, so check it against the decision report before shipping it.
