"""Corpus label parsing and the mapping from acted emotions to EMOTE's states.

Only the three acoustic states are trained. ``uncertain`` is not a class the audio can show: it is
EMOTE abstaining (low confidence, bad audio, too little speech), decided at run time in
``air.emote.model``. Clips whose label is ambiguous get ``state=None`` and are left out of training.

Mapping (from the plan, adapted to what CREMA-D actually annotates):

=====================  =======================================================================
acted emotion          state
=====================  =======================================================================
anger                  agitated
fear, high intensity   agitated
fear, low intensity    subdued_distress
disgust, high          agitated
disgust, low           left out (mild disgust is neither calm nor distressed)
sadness                subdued_distress
neutral, happy         calm (RAVDESS "calm" too)
surprise (RAVDESS)     left out
=====================  =======================================================================

"High intensity" for CREMA-D is the acted level HI on the one sentence with levels (IEO), and
otherwise the crowd's voice-only intensity rating at or above that emotion's median. For RAVDESS it
is the acted "strong" intensity.

``distress`` (the binary target of the distress head) is ``agitated or subdued_distress``. A
valence cut-off on agitated clips, as the plan suggested, needs valence labels these corpora do not
have, so it is not applied. ``quiet_distress`` marks the subdued_distress clips so their recall can
be reported on its own.

``detail`` is the richer internal label (``DETAIL_STATES``, see ``map_detail``). It always nests
inside ``state``.

Arousal / valence targets for the CCC report are circumplex coordinates of the acted category,
scaled down for low intensity. They are a proxy, not rated dimensions; say so whenever CCC is quoted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TRAINED_STATES = ("calm", "agitated", "subdued_distress")
# Richer internal estimates (``EmoteState.detail``). Each nests inside one coarse state above, so the
# two heads never disagree about which side of the calm / distress line a label sits on.
DETAIL_STATES = ("calm", "stressed", "angry", "distressed", "resigned")
DETAIL_PARENT = {"calm": "calm", "stressed": "agitated", "angry": "agitated",
                 "distressed": "subdued_distress", "resigned": "subdued_distress"}

CREMA_EMO = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
RAVDESS_EMO = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "anger", "06": "fear", "07": "disgust", "08": "surprise",
}
# Circumplex coordinates (arousal, valence) in -1..1 at full intensity.
CIRCUMPLEX = {
    "neutral": (0.0, 0.0),
    "calm": (-0.4, 0.3),
    "happy": (0.5, 0.7),
    "sad": (-0.5, -0.6),
    "anger": (0.8, -0.6),
    "fear": (0.7, -0.6),
    "disgust": (0.3, -0.7),
    "surprise": (0.7, 0.3),
}
LOW_INTENSITY_SCALE = 0.6


def map_state(emotion: str, high: bool) -> str | None:
    """Map an acted CREMA-D/RAVDESS emotion and intensity to a public EMOTE state (None = left out)."""
    if emotion == "anger":
        return "agitated"
    if emotion == "fear":
        return "agitated" if high else "subdued_distress"
    if emotion == "disgust":
        return "agitated" if high else None
    if emotion == "sad":
        return "subdued_distress"
    if emotion in ("neutral", "happy", "calm"):
        return "calm"
    return None


def map_detail(emotion: str, high: bool) -> str | None:
    """Detailed state (five of the seven project-level states; evasive / cooperative are not acoustic).

    anger, high disgust -> angry; high fear -> stressed; low fear and high-intensity sadness ->
    distressed (audibly upset but not loud); low-intensity sadness -> resigned (flat, withdrawn).
    These are acted proxies for the project's categories, not validated call-centre labels.
    """
    if emotion == "anger":
        return "angry"
    if emotion == "disgust":
        return "angry" if high else None
    if emotion == "fear":
        return "stressed" if high else "distressed"
    if emotion == "sad":
        return "distressed" if high else "resigned"
    if emotion in ("neutral", "happy", "calm"):
        return "calm"
    return None


def av_target(emotion: str, high: bool) -> tuple[float, float]:
    """Circumplex arousal/valence target for an acted category, scaled down for low intensity."""
    if emotion not in CIRCUMPLEX:  # unlabelled (e.g. MOSEI "ambiguous")
        return float("nan"), float("nan")
    a, v = CIRCUMPLEX[emotion]
    s = 1.0 if (high or emotion in ("neutral", "calm")) else LOW_INTENSITY_SCALE
    return a * s, v * s


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df["state"] = [map_state(e, h) for e, h in zip(df.emotion, df.high, strict=True)]
    df["detail"] = [map_detail(e, h) for e, h in zip(df.emotion, df.high, strict=True)]
    df["distress"] = df.state.isin(["agitated", "subdued_distress"]).astype(int)
    df["quiet_distress"] = (df.state == "subdued_distress").astype(int)
    av = [av_target(e, h) for e, h in zip(df.emotion, df.high, strict=True)]
    df["arousal_target"] = [a for a, _ in av]
    df["valence_target"] = [v for _, v in av]
    return df


def load_crema(root: str | Path) -> pd.DataFrame:
    """CREMA-D clip table. ``root`` holds ``AudioWAV/``, ``finishedResponses.csv`` and
    ``processedResults/summaryTable.csv`` (or ``summaryTable.csv``) from the CREMA-D repository."""
    root = Path(root)
    summ_path = root / "processedResults" / "summaryTable.csv"
    if not summ_path.exists():
        summ_path = root / "summaryTable.csv"
    summ = pd.read_csv(summ_path).set_index("FileName")
    resp = pd.read_csv(root / "finishedResponses.csv", low_memory=False)
    voice = resp[resp.queryType == 1]  # 1 = audio only (2 = face, 3 = audio-visual)
    rows = []
    for name in summ.index:
        actor, sentence, emo, level = name.split("_")
        rows.append({"clip": name, "speaker": f"crema_{actor}", "sentence": sentence,
                     "emotion": CREMA_EMO[emo], "acted_level": level,
                     "path": str(root / "AudioWAV" / f"{name}.wav")})
    df = pd.DataFrame(rows)
    # share of voice-only raters who picked the acted emotion (respEmo codes are first letters)
    agree = (voice.assign(hit=voice.respEmo == voice.clipName.str.split("_").str[2].str[0])
             .groupby("clipName").hit.mean())
    df["voice_agreement"] = df["clip"].map(agree).fillna(0.0).to_numpy()
    df["voice_level"] = pd.to_numeric(df["clip"].map(summ.VoiceLevel), errors="coerce").to_numpy()
    med = df.groupby("emotion").voice_level.transform("median")
    df["high"] = np.where(df.acted_level.isin(["HI", "LO", "MD"]), df.acted_level == "HI",
                          df.voice_level >= med)
    return _finish(df)


def load_ravdess(root: str | Path) -> pd.DataFrame:
    """RAVDESS speech table from ``Actor_XX/03-01-EE-II-SS-RR-AA.wav`` files (audio-only speech)."""
    rows = []
    for p in sorted(Path(root).rglob("*.wav")):
        parts = p.stem.split("-")
        if len(parts) != 7 or parts[0] != "03" or parts[1] != "01":
            continue
        rows.append({"clip": p.stem, "speaker": f"ravdess_{parts[6]}", "sentence": parts[4],
                     "emotion": RAVDESS_EMO[parts[2]], "acted_level": parts[3],
                     "high": parts[3] == "02", "voice_agreement": np.nan, "path": str(p)})
    return _finish(pd.DataFrame(rows))


def sample_weight(df: pd.DataFrame) -> np.ndarray:
    """Down-weight clips listeners could not recognise from the voice (CREMA-D voice agreement)."""
    a = df.voice_agreement.fillna(1.0).to_numpy()
    return 0.4 + 0.6 * a


@dataclass(frozen=True)
class SpeakerSplit:
    """Speaker ids in each split; every split is by speaker, never by clip."""
    train: np.ndarray
    calib: np.ndarray
    test: np.ndarray


def speaker_split(speakers: pd.Series, seed: int = 0, test_frac: float = 0.2,
                  calib_frac: float = 0.15) -> SpeakerSplit:
    """Boolean masks; every speaker is in exactly one part (never split by clip)."""
    uniq = np.array(sorted(speakers.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_test = round(test_frac * len(uniq))
    n_cal = round(calib_frac * len(uniq))
    test_s, cal_s = set(uniq[:n_test]), set(uniq[n_test:n_test + n_cal])
    s = speakers.to_numpy()
    test = np.isin(s, list(test_s))
    calib = np.isin(s, list(cal_s))
    return SpeakerSplit(train=~(test | calib), calib=calib, test=test)


MELD_EMO = {"neutral": "neutral", "joy": "happy", "sadness": "sad", "anger": "anger", "fear": "fear",
            "disgust": "disgust", "surprise": "surprise"}


def load_meld(root: str | Path, split: str = "test") -> pd.DataFrame:
    """MELD (Friends TV dialogue, real conversational speech with background noise and laughter).

    Only the emotion label and speaker are read. The CSV also holds the spoken words; that column is
    dropped on load and never used. Intensity is not annotated, so every clip counts as "high"
    (fear -> agitated, disgust -> agitated; sadness -> subdued_distress either way). ``test`` is the
    development check, ``dev`` is locked (config/demo_holdout.yaml) and ``train`` is trained on. Dialogue
    ids restart in every split, so non-test clips carry the split in their id. The main cast speaks in
    every split, so MELD is not speaker-independent: report non-cast speakers separately.
    """
    root = Path(root)
    meta = pd.read_csv(root / f"{split}.csv", usecols=["Speaker", "Emotion", "Dialogue_ID", "Utterance_ID"])
    rows = []
    for spk, emo, dia, utt in meta.itertuples(index=False):
        path = root / split / f"dia{dia}_utt{utt}.flac"
        if path.exists():
            tag = "" if split == "test" else f"{split}_"
            rows.append({"clip": f"meld_{tag}dia{dia}_utt{utt}", "speaker": f"meld_{spk}", "sentence": str(dia),
                         "emotion": MELD_EMO[emo], "acted_level": "XX", "high": True,
                         "voice_agreement": np.nan, "path": str(path)})
    return _finish(pd.DataFrame(rows))


MOSEI_NEG = ("anger", "sad", "fear", "disgust")
MOSEI_EMO = {"anger": "anger", "sad": "sad", "fear": "fear", "disgust": "disgust"}


def mosei_test_video(video: str, frac: float = 0.2) -> bool:
    """Fixed video-level split for CMU-MOSEI: ~20% of videos (one speaker each) are development test."""
    import zlib

    return zlib.crc32(video.encode()) % 1000 < frac * 1000


def load_mosei(root: str | Path) -> pd.DataFrame:
    """CMU-MOSEI segments (YouTube monologues: natural, unscripted speech; one speaker per video).

    Read from the ``cairocode/cmu_mosei_wav`` parquet export. Only the video id, the emotion
    intensities (0-3, mean of annotators who saw video, text and audio) and the audio are read; the
    transcript columns are never loaded. Clips are written once to ``root/wav``. Labels: distress when
    the strongest of anger / sadness / fear / disgust is >= 0.67 (at least two of three annotators),
    calm when all four are 0 (``happy`` if happiness >= 0.67, else ``neutral``); anything in between is
    left unlabelled. Annotators saw the video too, so these are noisier voice labels than CREMA-D's.
    """
    import pyarrow.parquet as pq

    root = Path(root)
    wav = root / "wav"
    wav.mkdir(exist_ok=True)
    cols = ["video", "start_time", "happy", *MOSEI_NEG, "audio"]
    rows = []
    for f in sorted(root.glob("train-*.parquet")):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            for r in batch.to_pylist():
                vid = str(r["video"])
                clip = f"mosei_{vid}_{r['start_time']:.2f}"
                path = wav / f"{clip}.wav"
                if not path.exists():
                    path.write_bytes(r["audio"]["bytes"])
                neg = {k: float(r[k]) for k in MOSEI_NEG}
                top = max(neg, key=neg.get)
                if neg[top] >= 0.67:
                    emo = MOSEI_EMO[top]
                elif neg[top] == 0:
                    emo = "happy" if float(r["happy"]) >= 0.67 else "neutral"
                else:
                    emo = "ambiguous"
                rows.append({"clip": clip, "speaker": f"mosei_{vid}", "sentence": vid, "emotion": emo,
                             "acted_level": "XX", "high": True, "voice_agreement": np.nan, "path": str(path)})
    df = pd.DataFrame(rows).drop_duplicates("clip")
    return _finish(df)
