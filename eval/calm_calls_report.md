# False alarms on neutral speech

**Data provenance.** LibriSpeech dev-clean (read audiobook speech, CC BY 4.0) stitched into one call per speaker. Public-corpus check of false alarms on neutral speech; not real call data.

Every tick is calm, so anything but normal mode is a false alarm. `fit` = the speakers the prior was chosen on; `check` = the other half.

| distress_prior | Half | Calls | Normal share | De-escalate share | Calls handed off | Distress median | Distress p90 | Ticks ≥ 0.4 | Ticks ≥ 0.7 |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | fit | 12 | 59.4% | 40.6% | 0% | 0.10 | 0.39 | 9.6% | 0.4% |
| 0.25 | check | 12 | 61.9% | 28.1% | 17% | 0.12 | 0.40 | 9.9% | 1.4% |
| 0.35 | fit | 12 | 46.1% | 48.2% | 17% | 0.15 | 0.48 | 15.3% | 1.8% |
| 0.35 | check | 12 | 41.8% | 44.3% | 33% | 0.17 | 0.49 | 17.1% | 3.5% |
| 0.5 | fit | 12 | 25.8% | 49.7% | 33% | 0.23 | 0.61 | 26.8% | 5.3% |
| 0.5 | check | 12 | 20.4% | 63.3% | 33% | 0.26 | 0.62 | 31.0% | 6.0% |

Chosen on the fit half: distress_prior = 0.25. A lower prior also lowers sensitivity to real distress, so check it against the decision report before shipping it.
