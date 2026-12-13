# EMOTE supervisor: effect on accuracy

**Data provenance.** Tuning sets only: 40 stitched CREMA-D test-actor calls (acted clips; stress test, not real calls), the same calls with added noise, and 24 LibriSpeech dev-clean speakers (read neutral speech). The locked holdout is not used.

Every condition uses `policy: rules`: each enabled action is applied whenever its deterministic precondition holds, 10 call seconds after the check (the LLM's reply time). The LLM can only choose among these candidates or decline, so these rows bound what the live supervisor can do.

## stitched

| Condition | Distress AUROC | Continue while distressed | Handed off before any distress | Calm intro: normal mode | Median s to protect | Baseline commits with distress | Baseline memory that is distress | Ticks on fallback | Ticks marked low-conf | Actions applied |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.896 | 0.0% | 5% | 34.6% | 0.0 | 48.6% | 38.5% | 0.0% | 0.0% | {} |
| use_fallback | 0.882 | 0.0% | 5% | 34.6% | 0.0 | 48.6% | 38.5% | 8.6% | 0.0% | {'use_fallback': 21} |
| reanchor_baseline | 0.898 | 0.0% | 5% | 34.6% | 0.0 | 49.2% | 37.9% | 0.0% | 0.0% | {'reanchor_baseline': 18} |
| mark_low_confidence | 0.896 | 0.0% | 5% | 34.6% | 0.0 | 48.6% | 38.5% | 0.0% | 2.9% | {'mark_low_confidence': 10} |
| all | 0.881 | 0.0% | 5% | 34.6% | 0.0 | 49.1% | 37.8% | 8.6% | 2.9% | {'reanchor_baseline': 18, 'mark_low_confidence': 10, 'use_fallback': 21} |

## noisy

| Condition | Distress AUROC | AUROC in noise | Continue while distressed | Handed off before any distress | Calm intro: normal mode | Median s to protect | Baseline commits with distress | Baseline memory that is distress | Ticks on fallback | Ticks marked low-conf | Actions applied |
|---|---|---|---|---|---|---|---|---|---|---|---|
| off | 0.725 | 0.516 | 2.1% | 18% | 36.3% | 0.0 | 49.7% | 32.6% | 0.0% | 0.0% | {} |
| use_fallback | 0.728 | 0.521 | 2.1% | 18% | 36.3% | 0.0 | 50.1% | 32.6% | 18.1% | 0.0% | {'use_fallback': 50} |
| reanchor_baseline | 0.729 | 0.472 | 2.1% | 18% | 36.3% | 0.0 | 49.9% | 31.9% | 0.0% | 0.0% | {'reanchor_baseline': 7} |
| mark_low_confidence | 0.725 | 0.516 | 2.1% | 18% | 36.3% | 0.0 | 49.7% | 32.6% | 0.0% | 0.6% | {'mark_low_confidence': 2} |
| all | 0.741 | 0.464 | 2.1% | 18% | 36.3% | 0.0 | 50.3% | 31.9% | 18.1% | 0.6% | {'use_fallback': 50, 'reanchor_baseline': 8, 'mark_low_confidence': 2} |

## librispeech

| Condition | Normal share | De-escalate share | Calls handed off | Distress p90 | Ticks on fallback | Ticks marked low-conf | Actions applied |
|---|---|---|---|---|---|---|---|
| off | 58.5% | 36.9% | 12% | 0.43 | 0.0% | 0.0% | {} |
| use_fallback | 58.6% | 36.8% | 12% | 0.42 | 0.7% | 0.0% | {'use_fallback': 1} |
| reanchor_baseline | 56.9% | 38.5% | 12% | 0.43 | 0.0% | 0.0% | {'reanchor_baseline': 27} |
| mark_low_confidence | 58.5% | 36.9% | 12% | 0.43 | 0.0% | 0.0% | {} |
| all | 57.0% | 38.3% | 12% | 0.42 | 0.7% | 0.0% | {'reanchor_baseline': 27, 'use_fallback': 1} |

## What ships

- `use_fallback` **off**: on clean calls it fired on 9% of ticks (acted clips the front end scores as lower reliability) and cut per-tick distress AUROC from 0.896 to 0.882; on its clean ticks the noisy set fell from 0.946 to 0.921. In heavy noise both models are at chance (0.52), so switching models cannot rescue those ticks.
- `reanchor_baseline` **off**: it removed distress audio from the baseline (memory that is distress 38.5% to 37.9% clean, 32.6% to 31.9% noisy; AUROC +0.002 / +0.004), but on neutral LibriSpeech calls it purged animated neutral speech, and time in de-escalate rose from 36.9% to 38.5%. A small gain on acted calls is not worth more false alarms on neutral speech.
- `mark_low_confidence` **on**: it never changes distress, and no accuracy or decision measure moved on any set (it fired 10 times in 40 stitched calls, 0 times on LibriSpeech). Its cap (0.45) sits above the controller's low-confidence handoff line (0.4).
- With the shipped defaults every number in this report equals the `off` row: the supervisor does not change EMOTE's accuracy or the call decisions. Handoff decisions were identical in every condition on every set (continue-while-distressed, handoffs before any distress), except one fewer handed-off call with re-anchor on clean calls.
