# Evaluation

How every reported number is produced, on which data, and what it does and does not show. [`eval/RESULTS.md`](../eval/RESULTS.md) is the source of truth for the release; the README table quotes it.

## Principles

1. **Speaker-independent.** Every split is by speaker. No speaker contributes to both fitting and scoring of the same number.
2. **Separate questions, separate reports.** Detection (is the caller distressed now?), forecasting (will they be soon?) and decision quality (did the agent do the right thing?) are measured on their own, so a good number in one cannot hide a bad one in another.
3. **Oracle vs real perception.** The decision report replays each call twice: once with the true state fed to the controller and HAMILTON (the policy alone), once with EMOTE's real output. The gap is the cost of imperfect perception.
4. **Provenance on every report.** Each report opens with the data it used and states that acted or stitched data is not real-world validation.
5. **Speaker-level confidence intervals.** 95% intervals resample whole speakers (1,000 draws for AUROC, 200 for decision metrics), because ticks and clips from one speaker are not independent.

## Data

| Corpus | What it is | Used for |
|---|---|---|
| CREMA-D | 91 actors, 6 acted emotions, 2 intensities | Training (51 actors), calibration (14), test (18), locked set (8) |
| RAVDESS | 24 actors, acted speech | Cross-corpus test only; actors 19–24 locked |
| MELD | Real TV dialogue (Friends) | Non-acted check; test split for development, dev split locked |
| LibriSpeech | Read audiobook speech, neutral | False alarms on calm speech; dev-clean for choosing the distress prior, test-clean locked |
| Stitched calls | Acted clips from one CREMA-D speaker joined into a call (8 state blocks of about 9 s, separated by room-noise pauses) | Stress test of the live loop and the decisions |

Labels (from [`src/air/emote/labels.py`](../src/air/emote/labels.py)): anger and high-intensity fear or disgust are *agitated*; sadness and low-intensity fear are *subdued distress*; neutral and happy are *calm*. Distress = agitated or subdued distress. Clips are weighted by voice-only rater agreement.

## The locked final-test set

After the 18 CREMA-D test actors were used to tune decision thresholds on 12 December, they no longer give a clean estimate. We therefore reserved a fresh set in [`config/demo_holdout.yaml`](../config/demo_holdout.yaml) before the final retrain:

- 8 CREMA-D actors, removed from the training pool;
- RAVDESS actors 19–24;
- the MELD dev split (MELD's main cast appears in every split, so this is a dialogue-level, not speaker-level, holdout);
- LibriSpeech test-clean (40 speakers, disjoint from dev-clean);
- 5 stitched demo calls built only from the 8 locked CREMA-D actors (`python -m air.evaluation.demo_calls`).

[`src/air/holdout.py`](../src/air/holdout.py) provides `drop()` and `assert_clean()`, which every fitting and tuning script calls; [`tests/test_holdout.py`](../tests/test_holdout.py) checks that the locked actors are outside the calibration and test splits and that `assert_clean` refuses them. The frozen release was scored on it once, on 14 December 2026: [`eval/RESULTS.md`](../eval/RESULTS.md).

## Reproducing the results

The release's results on the locked set are in [`eval/RESULTS.md`](../eval/RESULTS.md), which lists every command (`python -m air.evaluation.judging extract | score | calls | render`). Other generators:

| What | Command |
|---|---|
| Train the EMOTE bundles and their development report | `python -m air.emote.train`, then `python -m air.emote.eval_stream` and `python -m air.emote.report` |
| Channel benchmark (clean or telephone) | `python -m air.emote.benchmark --channel telephone` |
| Forecaster with/without comparison | `python -m air.forecast.collect --split test --out data/interim/forecast/test.parquet`, then `python -m air.forecast.compare` |
| Decision quality with oracle and real perception | `python -m air.evaluation.decisions --ticks data/interim/forecast/test.parquet` |
| Calm calls (false handoffs on neutral speech) | `python -m air.evaluation.calm_calls --root <LibriSpeech folder>` |
| HAMILTON Qwen3 agent vs ranker on identical EMOTE output | `python -m air.evaluation.agents_eval --ticks data/interim/forecast/test.parquet` (raw results: `eval/agents_eval.json`) |
| One-off noises (ESC-50) | `python -m air.evaluation.transients --esc <ESC-50 parquet folder>` (raw results: `eval/transients_report.json`) |
| Team recordings, Krippendorff's alpha | `python -m air.evaluation.team_recordings <folder>` |

Any recording can also be scored end to end: put a `<name>.labels.csv` (`start,end,state`) next to `<name>.wav`, run `python -m air.pipeline <folder> --out runs`, then `python -m air.evaluation.decisions --ticks runs/all_ticks.parquet`.
