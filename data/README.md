# Data

Nothing in `data/raw/` or `data/interim/` is committed. Planned sources:

- CREMA-D (ODbL): main training set for state and distress heads. Split by actor, never by clip.
- RAVDESS (CC BY-NC-SA 4.0): cross-corpus test set only.
- Forecaster: per-second EMOTE output on stitched CREMA-D calls (`data/interim/forecast/`), calibration actors to fit the observation model, test actors to evaluate. The earlier synthetic Monte Carlo dataset is not used.
- Team recordings (with signed consent): demo calls.

## Getting the EMOTE data

```bash
python -m air.emote.fetch model crema ravdess   # model -> models/w2v2-msp-dim/, audio -> data/raw/
```

- CREMA-D comes from the CheyneyComputerScience/CREMA-D GitHub repository (WAVs via Git LFS, plus
  `finishedResponses.csv` for the voice-only rater agreement and `processedResults/summaryTable.csv`).
- RAVDESS speech comes from Zenodo record 1188976 (`Audio_Speech_Actors_01-24.zip`, 48 kHz, resampled to 16 kHz on load).
- The audEERING model comes from Zenodo record 6221127 (official ONNX export). The Hugging Face
  copy needs the `*.hf.co` CDN hosts, which cloud sessions may block; the Zenodo copy is the same network.

`python -m air.emote.extract` writes per-clip features to `data/interim/emote/` (not committed).
