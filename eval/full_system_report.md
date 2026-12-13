# Full system test: accuracy, decisions, and each agent on vs off

As of 2026-12-13. Model: CREMA-D + CMU-MOSEI EMOTE bundles (PR 7, smoothing 0.35, prior 0.25), deterministic safety controller, HAMILTON ranker v2, HAMILTON Qwen3 agent (PR 12, qwen3:1.7b Q4_K_M), EMOTE supervisor (PR 13, shipped defaults: mark-low-confidence only). Tuning data only; the locked holdout (`config/demo_holdout.yaml`) was not scored and is still available for one final run.

**Provenance.** Acted speech (CREMA-D, RAVDESS), stitched acted calls, read speech (LibriSpeech dev-clean), YouTube monologues (MOSEI) and TV dialogue (MELD), plus ESC-50 sound effects for the transient test. None of it is real collections-call audio. Latency was measured on a 4 vCPU cloud machine with no GPU, so it only indicates relative cost. The stage laptop (i7-13650HX, RTX 5060) will be faster.

## Headline

- **Safety holds in every condition.** Nothing continues to push a caller while they are distressed (0.0% in all runs). The agents never changed a safety mode on any tick.
- **EMOTE is strong on acted speech and weak on natural speech.** Distress AUROC is 0.91 on CREMA-D, 0.92 per tick on stitched calls, 0.70 on MOSEI and 0.67 on MELD.
- **Over-caution is the main decision-quality cost.** In the calm opening the controller is in normal mode only 34% of the time, against 100% with perfect perception.
- **The HAMILTON LLM agent makes the assistant more careful, never less.** It agreed with the ranker on 96.7% of ticks. Where it differed, it chose slow-down instead of a restructuring offer (112 of 113 ticks), which cut offers made to a distressed caller from 59 ticks to 14.
- **The supervisor changes nothing as shipped.** Forced on, each of its actions moves AUROC by at most ±0.017 and changes no decision.
- **The agents roughly triple EMOTE tick time on a CPU-only 4-core machine.** The p50 goes from 178 to 500 ms and the p95 from 234 to 656 ms. No tick exceeded 1 s.
- **One-off noises rarely trigger action.** In calm calls, 0 of 171 coughs, bangs, clicks and laughs caused a handoff, and 3 (1.8%) caused a de-escalation. Loud noises during distress do delay handoffs, though (see Transients).

## 1. EMOTE accuracy

| Set | Distress AUROC | Calibration (ECE) | Detection at 0.5 (recall / false alarm) | Detection at 0.7 (recall / false alarm) |
|---|---|---|---|---|
| CREMA-D test (clip) | 0.911 (0.89–0.93) | 0.039 | 0.91 / 0.27 | 0.82 / 0.14 |
| CREMA-D test, telephone channel | 0.894 | 0.023 | 0.89 / 0.28 | n/a |
| RAVDESS (never trained on) | 0.723 | 0.226 | 0.92 / 0.75 | 0.86 / 0.60 |
| RAVDESS, telephone channel | 0.702 | 0.242 | 0.93 / 0.85 | n/a |
| MOSEI test (natural) | 0.699 (0.64–0.75) | 0.085 | 0.10 / 0.05 | 0.06 / 0.02 |
| MELD test (natural, never trained on) | 0.668 (0.64–0.70) | 0.165 | 0.27 / 0.10 | 0.18 / 0.06 |
| Stitched calls, per tick, single-state windows after baseline | 0.918 | 0.19 (under-confident) | 0.71 / 0.07 | 0.36 / 0.007 |
| Stitched calls, every tick vs the true state at that moment | 0.771 | 0.10 | 0.62 / 0.22 | 0.31 / 0.05 |
| Stitched calls with white-noise stretches | 0.788 | n/a | n/a | n/a |

- **The handoff rule is 3 of the last 5 ticks at ≥ 0.7.** On stitched calls, 57% of distress blocks reach 0.7 after the baseline is ready, and 94% reach 0.4, which is the de-escalate line.
- **Stitched calls are under-confident.** About 83% of ticks scored 0.4–0.6 are truly distress. This is the cost of the 0.25 prior, which was chosen so calm callers stay calm.
- **On calm read speech (24 LibriSpeech calls),** the controller is in normal mode on 94% of ticks with 0 handoffs. Distress p90 is 0.17.
- **On natural speech,** the model ranks distress above chance but rarely crosses its thresholds. At 0.5, recall is 10% on MOSEI and 27% on MELD. Real callers may therefore get de-escalation late or not at all.

## 2. Decision quality (40 stitched calls, ranker only)

| Perception | Continue while distressed | Handed off before any distress | Calm intro: normal mode | Calm intro: continue executed | Calls handed off | Median first handoff | Restructuring offers to a distressed caller |
|---|---|---|---|---|---|---|---|
| Oracle (true state) | 0.0% | 0% | 100% | 100% | 100% | n/a | n/a |
| EMOTE | 0.0% | 2.5% (1 of 40) | 34.1% | 12.1% | 92.5% | 35 s | 59 ticks |

Protection is immediate: the median delay from distress onset to the first non-continue action is 0 s. The cost is over-caution. In calm openings the assistant mostly slows down instead of continuing, because EMOTE's calm-intro distress sits around 0.4 before the baseline settles.

On the 5 runner calls (end to end, real time), 4 of 5 hand off, at 16–45 s. One call (democall03) de-escalates from the first second and never hands off. Continue-while-distressed is 0 in every call.

## 3. HAMILTON: Qwen3 agent vs ranker only

These runs replay the same 40 calls and the same EMOTE output, paced so the LLM's reply time matches the laptop's (one call second per 0.75 s of wall time). One extra busy process stands in for EMOTE, and Ollama ran with 3 threads.

| Measure | Ranker only | With Qwen3 agent |
|---|---|---|
| Continue while distressed | 0.0% | 0.0% |
| Handed off before any distress | 2.5% | 2.5% |
| Calls handed off / median first handoff | 92.5% / 35 s | 92.5% / 35 s |
| Restructuring share of ticks | 4.2% | 1.0% |
| Restructuring offers to a distressed caller | 59 ticks | 14 ticks |
| Action switches per minute | 2.2 | 1.7 |
| Agreement with the ranker | n/a | 96.7% of ticks |
| Ticks where the agent's choice was used | n/a | 12.9% |
| Proposals: accepted / rejected by the validator | n/a | 30 / 1 (stale) |
| Agent reply time | n/a | median 17 s wall (15–22 s), about 23 s on the laptop |
| Calls that got a proposal before a mode change or handoff | n/a | 21 of 40 |
| Handoff briefs written | n/a | 37 of 37 handoffs |

- **All 31 proposals were slow-down.** When the agent differed from the ranker, it was more careful on 112 of 113 ticks. The exception was one tick of restructuring that the validator allowed in place of slow-down.
- **35 agent runs were cancelled.** A mode change or handoff stopped them, because the stitched calls change state every ~10 s. On a 2–3 minute role-play the agent will land more often.
- **CPU oversubscription makes every agent call time out.** With Ollama at num_thread 4 plus 1–2 busy processes on 4 vCPUs, 0 of 4 agent calls finished within 60 s. With 3 threads plus 1 busy process the median was 17.9 s, and with 2 threads plus 2 busy processes it was 26.1 s. Keep Ollama's threads well below the core count, or run it on the GPU. On the stage laptop (14 cores and an RTX 5060), the GPU should make this a non-issue.

## 4. EMOTE supervisor: on vs off, each action forced on

The supervisor thread reran this on the current model (PR 13, commit 539bf2a). Each action was applied whenever its check fired, with a 10 s lag.

| Condition | Stitched AUROC | Noisy AUROC | Continue while distressed | Handed off before distress (stitched / noisy) | LibriSpeech: normal mode / handoffs / continue executed |
|---|---|---|---|---|---|
| Off | 0.918 | 0.788 | 0% | 2.5% / 18% | 94% / 0 / 46.2% |
| Fallback to eGeMAPS forced on | 0.914 | 0.771 | 0% | 2.5% / 18% | 94% / 0 / 46.4% |
| Baseline re-anchor forced on | 0.921 | 0.796 | 0% | 2.5% / 18% | 94% / 0 / 44.1% |
| Mark low confidence forced on (shipped) | 0.918 | 0.788 | 0% | 2.5% / 18% | 94% / 0 / 46.4% |
| All three | 0.919 | 0.797 | 0% | 2.5% / 18% | 94% / 0 / 44.5% |

In the live runs with both agents on, the supervisor's check fired 6 times across the 5 calls. Five times it was skipped because the model was busy with HAMILTON, which has priority. The sixth came after the call had already handed off. So it took 0 live actions.

## 5. Latency: agents off vs on (5 calls, real time, cloud 4 vCPU, no GPU)

| Condition | EMOTE ms p50 / p95 | Whole tick ms p50 / p95 | Ticks over 1 s | Agent proposals accepted | Safety modes vs ranker-only |
|---|---|---|---|---|---|
| Ranker only | 178 / 234 | 219 / 279 | 0 | n/a | n/a |
| HAMILTON agent, Ollama 4 threads | 507 / 673 | 561 / 718 | 0 | 3 | identical |
| Both agents, Ollama 4 threads | 500 / 656 | 549 / 704 | 0 | 3 | identical |
| HAMILTON agent, Ollama 2 threads | 579 / 665 | 619 / 705 | 0 | 2 | identical |
| Both agents, Ollama 2 threads | 576 / 647 | 615 / 688 | 0 | 2 | identical |

One agent decision is one tool round plus one forced answer. Each round took 9–31 s, about 21–33 s in total while EMOTE was running. The runner calls are only 44–95 s long, so most handoffs came before the agent finished, and it was cancelled for the briefing agent. A brief was written in 3 of the 4 handoff calls. In one brief, the peak time does not match the trajectory it describes, so briefs should be shown as LLM-written.

## 6. Transients: one-off noises

The test used 320 ESC-50 clips (coughing, sneezing, laughing, door knock, glass breaking, mouse click, clapping, can opening). They were injected every 8–16 s at SNR −5 to +5 dB against the speech level, on top of speech or in pauses. An event counts as causing an action if, within 8 s, the version with transients de-escalates, hands off or starts slowing down while the clean version does not.

| Set | Events | Caused handoff | Caused de-escalation | Caused slow-down | Distress change from event (median / p90) | Calls handed off, clean → with noises |
|---|---|---|---|---|---|---|
| 24 calm LibriSpeech calls | 171 | 0 | 3 (1.8%) | 14 (8.2%) | +0.00 / +0.04 | 0 → 0 |
| 20 stitched calls, events in calm speech | 23 | 0 | 0 | 0 | −0.01 / +0.19 | n/a |
| 20 stitched calls, whole call | 131 | n/a | n/a | n/a | n/a | 20 → 16 |

- **On calm calls, the share of ticks in normal mode was unchanged** (94.0% clean, 94.1% with noises). The 14 slow-downs are HAMILTON flipping between continue and slow-down, which sits close to a tie on calm read speech (46% continue when clean).
- **Mouse clicks caused 6 of the 17 actions,** door knocks 3, and clapping, coughing, glass breaking and sneezing 2 each. Laughing and can opening caused none.
- **Noise during distress delays protection.** With noises, 4 of 20 stitched calls no longer hand off, and the median first handoff moves from 36.5 s to 44.5 s. The controller still de-escalates: continue-while-distressed stays 0%. Loud non-speech sounds seem to dilute the 5 s window and lower its distress score.

## Takeaways for the demo

1. **The safety claims are solid.** In every condition, with or without each agent and with noise injected, the assistant never pushed a distressed caller, and the agents never changed a safety decision.
2. **Be careful about accuracy claims.** The 0.91–0.92 figures are on acted speech. On natural speech it is 0.67–0.70, with low recall at the thresholds. Say this plainly if judges ask.
3. **The visible weakness in a live demo is over-caution in the calm opening.** Expect slow-down early in the call. A role-play that opens with 20–30 s of calm speech gives the baseline time to settle.
4. **The HAMILTON agent adds care, not risk.** It mostly swaps restructuring offers for slow-down when the caller is upset. It needs about 25 s per decision on CPU, so a 2–3 minute call is the right length. On the stage laptop, check that Ollama uses the RTX GPU.
5. **The supervisor is effectively a no-op as shipped.** It is harmless, but don't present it as improving accuracy.
6. **One-off noises are unlikely to cause false handoffs.** Loud noise over distressed speech can delay a handoff by several seconds.

## Reproduce

```
python -m air.forecast.collect --split test --out data/interim/forecast/test.parquet
python -m air.evaluation.decisions --ticks data/interim/forecast/test.parquet
python -m air.evaluation.agents_eval --tick-s 0.75 --load 1 --threads 3      # needs Ollama + qwen3:1.7b
python -m air.pipeline data/democalls --speed 1 [--llm] [--supervisor off|llm] --out runs/X
python -m air.evaluation.transients --esc <dir with ESC-50 parquet files>    # HF ashraq/esc50
```
Results: `eval/agents_eval.json`, `eval/transients_report.json`, `eval/live_runs/*.summary.csv`, `eval/supervisor_report.md` (PR 13).
