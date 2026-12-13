# EMOTE supervisor: effect on accuracy

**Data provenance.** Tuning sets only: 40 stitched CREMA-D test-actor calls (acted clips; stress test, not real calls), the same calls with added noise, and 24 LibriSpeech dev-clean speakers (read neutral speech). The locked holdout is not used. Models: CREMA-D + CMU-MOSEI EMOTE bundles (PR 7, 2026-12-13), tracker smoothing 0.35.

Every condition uses `policy: rules`: each enabled action is applied whenever its deterministic precondition holds, 10 call seconds after the check (the LLM's reply time). The LLM can only choose among these candidates or decline, so these rows bound what the live supervisor can do.

## stitched

| Condition | Distress AUROC | Continue while distressed | Handed off before any distress | Calm intro: normal mode | Median s to protect | Baseline commits with distress | Baseline memory that is distress | Ticks on fallback | Ticks marked low-conf | Actions applied |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.918 | 0.0% | 2% | 34.1% | 0.0 | 47.9% | 38.4% | 0.0% | 0.0% | {} |
| use_fallback | 0.914 | 0.0% | 2% | 34.1% | 0.0 | 48.0% | 38.4% | 8.6% | 0.0% | {'use_fallback': 21} |
| reanchor_baseline | 0.921 | 0.0% | 2% | 34.1% | 0.0 | 49.4% | 38.3% | 0.0% | 0.0% | {'reanchor_baseline': 19} |
| mark_low_confidence | 0.918 | 0.0% | 2% | 34.1% | 0.0 | 47.9% | 38.4% | 0.0% | 5.1% | {'mark_low_confidence': 19} |
| all | 0.919 | 0.0% | 2% | 34.1% | 0.0 | 49.4% | 38.3% | 8.6% | 4.4% | {'reanchor_baseline': 19, 'mark_low_confidence': 16, 'use_fallback': 21} |

## noisy

| Condition | Distress AUROC | AUROC in noise | Continue while distressed | Handed off before any distress | Calm intro: normal mode | Median s to protect | Baseline commits with distress | Baseline memory that is distress | Ticks on fallback | Ticks marked low-conf | Actions applied |
|---|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.788 | 0.569 | 0.0% | 18% | 36.1% | 0.0 | 49.8% | 32.6% | 0.0% | 0.0% | {} |
| use_fallback | 0.771 | 0.553 | 0.0% | 18% | 36.1% | 0.0 | 49.6% | 32.6% | 18.1% | 0.0% | {'use_fallback': 50} |
| reanchor_baseline | 0.796 | 0.545 | 0.0% | 18% | 36.1% | 0.0 | 50.0% | 31.9% | 0.0% | 0.0% | {'reanchor_baseline': 6} |
| mark_low_confidence | 0.788 | 0.569 | 0.0% | 18% | 36.1% | 0.0 | 49.8% | 32.6% | 0.0% | 1.2% | {'mark_low_confidence': 4} |
| all | 0.797 | 0.534 | 0.0% | 18% | 36.1% | 0.0 | 49.8% | 31.9% | 18.1% | 0.9% | {'use_fallback': 50, 'reanchor_baseline': 6, 'mark_low_confidence': 3} |

## librispeech

| Condition | Normal share | De-escalate share | Calls handed off | Continue executed | Distress p90 | Ticks on fallback | Ticks marked low-conf | Actions applied |
|---|---|---|---|---|---|---|---|---|
| off | 94.0% | 6.0% | 0% | 46.2% | 0.17 | 0.0% | 0.0% | {} |
| use_fallback | 94.0% | 6.0% | 0% | 46.4% | 0.17 | 0.7% | 0.0% | {'use_fallback': 1} |
| reanchor_baseline | 94.0% | 6.0% | 0% | 44.1% | 0.17 | 0.0% | 0.0% | {'reanchor_baseline': 19} |
| mark_low_confidence | 94.0% | 6.0% | 0% | 46.4% | 0.17 | 0.0% | 0.9% | {'mark_low_confidence': 2} |
| all | 94.0% | 6.0% | 0% | 44.5% | 0.17 | 0.7% | 0.9% | {'reanchor_baseline': 19, 'use_fallback': 1, 'mark_low_confidence': 2} |

## What ships

- `use_fallback` **off**: it lowered per-tick distress AUROC on both acted sets (clean 0.918 to 0.914, noisy 0.788 to 0.771). It fires on 9% of clean ticks, on acted clips the front end scores as lower reliability, and in heavy noise wav2vec2 still beats the eGeMAPS bundle.
- `reanchor_baseline` **off**: it helps detection (AUROC +0.003 clean, +0.008 noisy; baseline memory that is distress 38.4% to 38.3% clean, 32.6% to 31.9% noisy) and leaves the controller's false alarms on LibriSpeech unchanged (94% normal, 0 handoffs), but on those neutral calls HAMILTON executed continue on 44.1% of ticks instead of 46.2% (more unnecessary slow-downs). It ships off under the rule that an action that hurts any measure is disabled; enabling it is one line in config/emote_supervisor.yaml.
- `mark_low_confidence` **on**: it never changes distress, and no accuracy or decision measure moved on any set beyond 0.2 points (it fired 19 times in 40 stitched calls, 2 on LibriSpeech). Its cap (0.45) sits above the controller's low-confidence handoff line (0.4).
- With the shipped defaults every number in this report equals the `off` row: the supervisor does not change EMOTE's accuracy or the call decisions. Continue-while-distressed (0%) and handoffs before any distress (2.5% clean, 17.5% noisy) were identical in every condition.
- Earlier run on the MELD-trained bundles (same defaults reached): fallback 0.896 to 0.882, re-anchor raised LibriSpeech de-escalate share 36.9% to 38.5%, low-confidence mark no change.
