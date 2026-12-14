# False alarms on neutral speech

**Data provenance.** LibriSpeech dev-clean (read audiobook speech, CC BY 4.0) stitched into one call per speaker. Public-corpus check of false alarms on neutral speech; not real call data.

Every tick is calm, so anything but normal mode is a false alarm. `fit` = the speakers the prior was chosen on; `check` = the other half.

| distress_prior | Half | Calls | Normal share | De-escalate share | Calls handed off | Distress median | Distress p90 | Ticks ≥ 0.4 | Ticks ≥ 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | fit | 20 | 72.2% | 27.8% | 0% | 0.09 | 0.29 | 3.8% | 0.2% |
| 0.5 | check | 20 | 84.9% | 10.3% | 5% | 0.07 | 0.24 | 2.9% | 0.2% |

Chosen on the fit half: distress_prior = 0.5. A lower prior also lowers sensitivity to real distress, so check it against the decision report before shipping it.
