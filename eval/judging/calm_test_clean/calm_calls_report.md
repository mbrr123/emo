# False alarms on neutral speech

**Data provenance.** LibriSpeech dev-clean (read audiobook speech, CC BY 4.0) stitched into one call per speaker. Public-corpus check of false alarms on neutral speech; not real call data.

Every tick is calm, so anything but normal mode is a false alarm. `fit` = the speakers the prior was chosen on; `check` = the other half.

| distress_prior | Half | Calls | Normal share | De-escalate share | Calls handed off | Distress median | Distress p90 | Ticks ≥ 0.4 | Ticks ≥ 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | fit | 20 | 91.3% | 8.7% | 0% | 0.03 | 0.14 | 0.5% | 0.0% |
| 0.25 | check | 20 | 93.9% | 6.1% | 0% | 0.03 | 0.11 | 0.4% | 0.0% |

Chosen on the fit half: distress_prior = 0.25. A lower prior also lowers sensitivity to real distress, so check it against the decision report before shipping it.
