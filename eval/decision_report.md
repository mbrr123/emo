# Decision quality (separate from detection and forecasting)

**Data provenance.** Stitched acted clips (CREMA-D test actors). Stress test of the decision loop only: not real-world validation and not ground truth for real state transitions.

`oracle` feeds the controller and HAMILTON the true state (distress ramping between 0.10 and 0.85 over 5 s after each change, confidence 0.9), so it measures the decision policy alone. `emote` feeds EMOTE's real recorded output on the same calls; the gap is the cost of imperfect perception. `ranker_v1` has the temporal-context and confidence inputs switched off; `ranker_v2` is the shipped ranker. The `before` row, when present, is the whole old stack: old baseline (no contamination guards), EMOTE using provisional baseline z-scores, old ranker.

| Perception / ranker | Continue while distressed | Median s to protect | Calls handed off before any distress | Calm intro: controller normal | Calm intro: continue executed | Calls handed off | Restructuring share | Action switches / min |
|---|---|---|---|---|---|---|---|---|
| before: emote_legacy/ranker_v1 | 0.0% (0.0%–0.0%) | 0.0 (0.0–0.0) | 60% (50%–70%) | 6.9% (5.5%–9.6%) | 5.8% (5.0%–6.8%) | 100% | 0.0% | 1.3 |
| oracle/ranker_v1 | 0.0% (0.0%–0.0%) | 0.0 (0.0–0.0) | 0% (0%–0%) | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) | 100% | 0.0% | 1.4 |
| oracle/ranker_v2 | 0.0% (0.0%–0.0%) | 0.0 (0.0–0.0) | 0% (0%–0%) | 100.0% (100.0%–100.0%) | 100.0% (100.0%–100.0%) | 100% | 0.0% | 1.4 |
| emote/ranker_v1 | 0.0% (0.0%–0.0%) | 0.0 (0.0–0.0) | 18% (9%–26%) | 21.5% (14.4%–30.0%) | 8.9% (6.6%–11.3%) | 100% | 0.1% | 1.3 |
| emote/ranker_v2 | 0.0% (0.0%–0.0%) | 0.0 (0.0–0.0) | 18% (9%–26%) | 21.5% (14.4%–30.0%) | 11.0% (8.8%–14.0%) | 100% | 0.1% | 1.6 |

Brackets: 95% interval from resampling whole speakers (200 draws).

Baseline contamination (EMOTE condition): 336 of 705 ticks committed to the caller's baseline had distress audio in their window (47.7%). Before the guards (legacy baseline): 437 of 909 (48.1%).

Lower is better except for the two calm-intro columns (the calm opening before the first distress block). Handoff latches for the call, so calm blocks after a handoff are not scored. The forecast is advisory (the controller ignores it), so these numbers do not depend on the forecaster; forecast quality is reported on its own in `forecast_report.md`.
