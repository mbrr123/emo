# Part 13. What we aim to build next

This part lists only work that MBRR agreed to or that a thread recorded as next, plus clearly labelled suggestions. It does not propose a different architecture. The established design (voice-only, no transcripts; EMOTE → advisory forecast → deterministic safety controller → HAMILTON inside the mask; LLM off the hot path; per-call baseline; local models) is to be preserved.

## 14.1 In progress right now (2026-12-12 night)

**Generalisation retrain** in the "Apply component decisions to EMOTE" thread (started 16:38 UTC on MBRR's "start retrain"). Status at 17:00 UTC:

- Done: MELD train downloaded (9,988 clips; the locked MELD dev split is untouched); augmentation written (speed, room reverb, pink/babble noise 5 to 20 dB, phone band, gain); training code extended (MELD train + augmented rows, corpus balance, stronger regularisation, blend-weight option).
- Running: feature extraction for MELD train and augmented copies (~2.5 h); "before" row (fallback model MELD test 0.51; main model still fitting).
- Next in that thread: train variants and pick on development data (RAVDESS, MELD test) with CREMA-D as a guard; benchmark before/after on CREMA-D, RAVDESS, MELD test, phone; re-check LibriSpeech false alarms and re-tune the prior on the tuning half; stitched-call decision metrics; **ship only if net better**; tell the live-demo, runner and repo-polish threads; report by morning IST.
- Target: MELD AUROC 0.68 to 0.72 (from ~0.66).

Anyone continuing should read that thread first; this handover does not know the outcome.

## 14.2 Immediate (before the demo, ~2026-12-15)

From the approved 3-day plan (`demo-plan` memory) and thread follow-ups:

| # | Item | Owner thread / note |
|---|---|---|
| 1 | Finish the retrain; ship only if net better; refresh README numbers and stale `eval/` reports (Part 8 E2) | component decisions; repo polish |
| 2 | Merge the PR stack in order #4, #5, #3, #7, #6, #8, #9, #10, then this handover PR; re-merge lower PRs into upper branches if they change | MBRR approves merges |
| 3 | Put the merged code and newest bundles on the laptop; run `selftest`; run the **Full call** view on the laptop at its screen size | live demo / dashboard |
| 4 | Team role-play recordings (20 to 30 min) on the demo setup; use for recalibration and for honest "real voice" numbers | team |
| 5 | Decide on the scripted voice assistant (deferred until the calm-opening fix; fix has landed) | MBRR |
| 6 | Decision-quality table separate from forecast quality for the judges | Day 3 |
| 7 | Score the locked final-test set **once** after code freeze | Day 3 |
| 8 | Rehearsal with the 2-minute script in `docs/live_demo.md`; code freeze | Day 3 |
| 9 | `ruff format` after the stack merges | repo polish |

Suggested small fixes that fit the current design (not yet agreed):

- Add `httpx` to `requirements-windows.txt` if the LLM explainer is to be shown (Part 8 D1).
- Measure the forecaster's effect on executed actions (Part 8 E1).
- Surface `status_errors` (Part 8 B1).

## 14.3 Medium term (after the hackathon)

- Calibrate on real (consented) call audio; the acted-data domain gap is the biggest accuracy limit.
- Reduce baseline contamination (48%) with earlier raw-feature freezes; measure with the same metric.
- Consider separating anger from vulnerability-related distress (policy decision).
- Fit forecaster transition rates on real calls; keep it advisory until it beats persistence.
- If calm-opening de-escalation stays high: don't latch or escalate on estimates before the baseline is ready (safety-controller tuning, needs MBRR's approval).
- Window-length sweep (3/5/8 s).
- Real dialogue state instead of the time-based script stand-in.
- Run and time Qwen3 on target hardware; keep it explanation-only.
- LICENSE and a licence review of non-commercial dependencies.

## 14.4 Long term (product)

- Telephony integration so a handoff actually transfers the call; TTS assistant using the half-duplex gate.
- Multi-call service around the same per-call pipeline (one pipeline object per call), with monitoring and audit logs of handoffs.
- Security for real data: authentication, encryption at rest, retention and consent.
- Commercially licensed replacements for openSMILE / the MSP-dim model / non-commercial datasets.

## 14.5 Decisions to preserve

| Decision | Date | Source |
|---|---|---|
| Voice only, no transcripts, English only | 2026-12-07 | context message, `test_no_transcripts.py` |
| Safety controller is deterministic, never waits on an LLM or model | 2026-12-07 | plan review, PR #2 |
| LLM only explains, off the hot path | 2026-12-07, kept 12-12 | component decisions |
| Monte Carlo forecaster kept as a fallback that must not affect accuracy | 2026-12-10 | MBRR |
| 4 emotion categories → modified, richer internal estimates kept | 2026-12-12 | component decisions |
| Pretrained emotion model kept, benchmarked | 2026-12-12 | component decisions |
| eGeMAPS kept; six acoustic indicators restored explicitly | 2026-12-12 | component decisions |
| Adaptive baseline kept and improved against contamination | 2026-12-12 | component decisions |
| Synthetic/acted data for testing only, not real validation; stitched recordings for stress tests only | 2026-12-12 | component decisions |
| HAMILTON ranker kept, with temporal context and confidence inputs | 2026-12-12 | component decisions |
| Evaluate forecasting and decision quality separately | 2026-12-12 | component decisions |
| Accuracy is the first priority; demo-first plan | 2026-12-12 | MBRR |
| Locked final-test set; never tune on it | 2026-12-12 | `config/demo_holdout.yaml` |
| Distress prior 0.25 | 2026-12-12 | PR #7 |
| Repo honest for AI review: no hidden reviewer instructions, limitations stated | 2026-12-12 | repo polish |
| Ask before merging PRs | standing | coordinator |
