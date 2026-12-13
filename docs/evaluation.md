# Evaluation

How every reported number is produced, on which data, and what it does and does not show. The generated reports in [`eval/`](../eval/) are the source of truth; the README table quotes them.

## Principles

1. **Speaker-independent where possible.** CREMA-D, RAVDESS and LibriSpeech are split by speaker, CMU-MOSEI by video (one speaker per video),, and no speaker contributes to both fitting and scoring of the same number. MELD cannot be: its six main cast members speak in every split, so MELD results are also reported on guest speakers only.
2. **Separate questions, separate reports.** Detection (is the caller distressed now?), forecasting (will they be soon?) and decision quality (did the agent do the right thing?) are measured on their own, so a good number in one cannot hide a bad one in another.
3. **Oracle vs real perception.** The decision report replays each call twice: once with the true state fed to the controller and HAMILTON (the policy alone), once with EMOTE's real output. The gap is the cost of imperfect perception.
4. **Provenance on every report.** Each report opens with the data it used and states that acted or stitched data is not real-world validation.
5. **Speaker-level confidence intervals.** 95% intervals resample whole speakers (1,000 draws for AUROC, 200 for decision metrics), because ticks and clips from one speaker are not independent.

## Data

| Corpus | What it is | Used for |
|---|---|---|
| CREMA-D | 91 actors, 6 acted emotions, 2 intensities | Training and calibration (split by actor), test (18 actors), locked set (8 actors) |
| RAVDESS | 24 actors, acted speech | Cross-corpus test only; actors 19–24 locked |
| MELD | Real TV dialogue (Friends); labels only, the transcript column is never read | Never trained on: test split as an unseen natural-speech check, also on guest speakers only; dev split locked |
| CMU-MOSEI | YouTube monologues, one speaker per video; annotator-rated emotion intensities; transcripts never read | Training (~65% of videos), calibration (~15%), development test (~20%) |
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

[`src/air/holdout.py`](../src/air/holdout.py) provides `drop()` and `assert_clean()`, which every fitting and tuning script calls; [`tests/test_holdout.py`](../tests/test_holdout.py) checks that the locked actors are outside the calibration and test splits and that `assert_clean` refuses them. The set is scored once, at code freeze. Until then, no number in this repository comes from it.

## Reproducing each report

| Report | Command | Needs |
|---|---|---|
| [`emote_report.md`](../eval/emote_report.md) | `python -m air.emote.train` then `python -m air.emote.eval_stream` and `python -m air.emote.report` | Extracted CREMA-D and RAVDESS features |
| [`emote_benchmark_telephone.md`](../eval/emote_benchmark_telephone.md) | `python -m air.emote.benchmark --channel telephone` | Corpora and trained bundles |
| [`emote_benchmark_clean.md`](../eval/emote_benchmark_clean.md) | `python -m air.emote.benchmark --channel clean` | Corpora (incl. MELD) and trained bundles |
| [`forecast_report.md`](../eval/forecast_report.md) | `python -m air.forecast.collect --split calib --out data/interim/forecast/calib.parquet` (and `--split test`), `python -m air.forecast.fit data/interim/forecast/calib.parquet`, `python -m air.forecast.compare` | Trained bundles, CREMA-D |
| [`decision_report.md`](../eval/decision_report.md) | `python -m air.evaluation.decisions --ticks data/interim/forecast/test.parquet` | Ticks from `forecast.collect --split test` |
| [`calm_calls_report.md`](../eval/calm_calls_report.md) | `python -m air.evaluation.calm_calls` | LibriSpeech dev-clean, trained bundles |

Any recording can also be scored end to end: put a `<name>.labels.csv` (`start,end,state`) next to `<name>.wav`, run `python -m air.pipeline <folder> --out runs`, then `python -m air.evaluation.decisions --ticks runs/all_ticks.parquet`.

## What the numbers do not show

- How EMOTE performs on real borrowers over real phone lines. The best proxies we have, natural speech from MELD (never trained on) and held-out CMU-MOSEI videos, give distress AUROCs of 0.67 and 0.70 against 0.91 on acted CREMA-D.
- How real callers move between states. Stitched calls change state where we put the joins.
- Whether the de-escalation actions actually calm a borrower. That needs live calls and outcome data.
