# False alarms on neutral speech

**Data provenance.** LibriSpeech dev-clean (read audiobook speech, CC BY 4.0) stitched into one call per speaker. Public-corpus check of false alarms on neutral speech; not real call data.

Every tick is calm, so anything but normal mode is a false alarm. `fit` = the speakers the prior was chosen on; `check` = the other half.

| distress_prior | Half | Calls | Normal share | De-escalate share | Calls handed off | Distress median | Distress p90 | Ticks ≥ 0.4 | Ticks ≥ 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| 0.3 | fit | 12 | 16.4% | 71.1% | 17% | 0.26 | 0.59 | 30.7% | 3.8% |
| 0.3 | check | 12 | 17.1% | 72.4% | 25% | 0.25 | 0.60 | 28.2% | 3.1% |
| 0.5 | fit | 12 | 7.4% | 46.0% | 67% | 0.43 | 0.76 | 54.7% | 18.9% |
| 0.5 | check | 12 | 5.8% | 45.3% | 75% | 0.42 | 0.76 | 52.2% | 16.9% |

Chosen on the fit half: distress_prior = 0.3. A lower prior also lowers sensitivity to real distress, so check it against the decision report before shipping it.
