"""Score the team's self-recorded matched-text set (Indian English + one Indian language) and report
inter-annotator agreement (Krippendorff's alpha).

Recording protocol (with signed consent): each speaker says the same fixed sentences in four moods
(calm, angry, stressed, distressed) in Indian English and in one Indian language. Teammates then
label every clip they did not record, blind to the intended mood where possible.

Input layout (one folder, sub-folders allowed; any audio format ffmpeg reads):

- Audio named ``<speaker>_<lang>_<sentence>_<mood>[_<anything>].<ext>``, e.g. ``p1_en_s3_angry.wav``
  or ``p2_hi_s6_calm_take2.m4a``. ``mood`` is calm | angry | stressed | distressed. Or give a
  ``manifest.csv`` with columns ``file,speaker,lang,sentence,mood`` (file relative to the folder),
  which overrides the file names.
- ``ratings.csv``: either long (``file,rater,label``) or wide (``file,<rater1>,<rater2>,...``), labels
  from the same four moods (blank = not rated). ``file`` is the audio file name (with or without
  extension).

    python -m air.evaluation.team_recordings /path/to/team_folder         # -> eval/team_recordings.{json,md}

The model is the frozen release (``models/emote``) and nothing is fitted on these clips. The caller
baseline for each speaker and language is that speaker's own calm clips in that language (the
offline stand-in for "the first calm seconds of the call"). Telephone-channel numbers use the same
8 kHz / 300-3400 Hz / mu-law path as ``air.emote.benchmark``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from air.emote.labels import av_target, map_detail, map_state

MOODS = ("calm", "angry", "stressed", "distressed")
# mood -> (acted emotion, high intensity) in the corpora's terms, so states and targets follow
# air.emote.labels exactly: calm -> calm; angry -> agitated/angry; stressed -> agitated/stressed;
# distressed -> subdued_distress/distressed.
MOOD_EMOTION = {"calm": ("neutral", True), "angry": ("anger", True), "stressed": ("fear", True),
                "distressed": ("sad", True)}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".mp4", ".3gp", ".amr", ".wma"}
NAME_RE = re.compile(r"^(?P<speaker>[^_]+)_(?P<lang>[^_]+)_(?P<sentence>[^_]+)_(?P<mood>[a-zA-Z]+)(?:_.*)?$")


# ---------------------------------------------------------------------------- agreement
def krippendorff_alpha_nominal(units: list[list[str]]) -> float:
    """Krippendorff's alpha for nominal data. ``units``: per item, the labels given by its raters
    (missing ratings simply absent). Items with fewer than two ratings are not pairable and dropped."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    cats = sorted({c for u in units for c in u})
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))  # coincidence matrix
    for u in units:
        m = len(u)
        counts = np.bincount([idx[c] for c in u], minlength=len(cats)).astype(float)
        o += (np.outer(counts, counts) - np.diag(counts)) / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    d_o = n - np.trace(o)
    d_e = (n * n - (n_c ** 2).sum()) / (n - 1)
    if d_e == 0:
        return 1.0
    return float(1 - d_o / d_e)


def bootstrap_alpha(units: list[list[str]], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    units = [u for u in units if len(u) >= 2]
    if len(units) < 3:
        return float("nan"), float("nan")
    vals = [krippendorff_alpha_nominal([units[i] for i in rng.integers(0, len(units), len(units))]) for _ in range(n)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------- input
def _stem(f: str) -> str:
    return Path(str(f)).stem if Path(str(f)).suffix.lower() in AUDIO_EXT else Path(str(f)).name


def clip_table(root: Path) -> pd.DataFrame:
    """One row per recording, from manifest.csv or the file names."""
    if (root / "manifest.csv").exists():
        m = pd.read_csv(root / "manifest.csv")
        m["path"] = [str(root / f) for f in m.file]
    else:
        rows, bad = [], []
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in AUDIO_EXT:
                continue
            g = NAME_RE.match(p.stem)
            if g is None:
                bad.append(p.name)
                continue
            rows.append({"file": p.name, "path": str(p), **g.groupdict()})
        if bad:
            print(f"skipped {len(bad)} files not named <speaker>_<lang>_<sentence>_<mood>: {bad[:5]}")
        m = pd.DataFrame(rows, columns=["file", "path", "speaker", "lang", "sentence", "mood"])
    if m.empty:
        return m
    m["mood"] = m.mood.str.lower().str.strip()
    unknown = sorted(set(m.mood) - set(MOODS))
    if unknown:
        print("unknown moods left out:", unknown)
        m = m[m.mood.isin(MOODS)]
    m["lang"] = m.lang.astype(str).str.lower()
    m["clip"] = [f"team_{_stem(f)}" for f in m.file]
    m["speaker_name"] = m.speaker.astype(str)
    m["speaker"] = "team_" + m.speaker_name + "_" + m.lang  # baseline is per speaker and language
    m["sentence"] = m.sentence.astype(str)
    emo = [MOOD_EMOTION[x] for x in m.mood]
    m["emotion"] = [e for e, _ in emo]
    m["high"] = [h for _, h in emo]
    m["acted_level"] = "XX"
    m["voice_agreement"] = np.nan
    m["state"] = [map_state(e, h) for e, h in emo]
    m["detail"] = [map_detail(e, h) for e, h in emo]
    m["distress"] = m.state.isin(["agitated", "subdued_distress"]).astype(int)
    m["quiet_distress"] = (m.state == "subdued_distress").astype(int)
    av = [av_target(e, h) for e, h in emo]
    m["arousal_target"] = [a for a, _ in av]
    m["valence_target"] = [v for _, v in av]
    return m.reset_index(drop=True)


def ratings_table(root: Path) -> pd.DataFrame:
    """Long table file_stem, rater, label."""
    p = root / "ratings.csv"
    if not p.exists():
        return pd.DataFrame(columns=["file", "rater", "label"])
    r = pd.read_csv(p)
    if not {"rater", "label"} <= set(r.columns):
        r = r.melt(id_vars=["file"], var_name="rater", value_name="label")
    r = r.dropna(subset=["label"])
    r["label"] = r.label.astype(str).str.lower().str.strip()
    r["file"] = [_stem(f) for f in r.file]
    return r[r.label.isin(MOODS)]


def to_wav(t: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Convert every recording to 16 kHz mono WAV (phones record m4a / ogg)."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for clip, src in zip(t["clip"], t.path, strict=True):
        dst = out / f"{clip}.wav"
        if not dst.exists():
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-ac", "1", "-ar", "16000", str(dst)],
                           check=True)
        paths.append(str(dst))
    t = t.copy()
    t["path"] = paths
    return t


# ---------------------------------------------------------------------------- scoring
def agreement(clips: pd.DataFrame, ratings: pd.DataFrame) -> dict:
    """Inter-rater alpha, rater accuracy against the intended mood, and the majority label per clip."""
    if ratings.empty:
        return {"note": "no ratings.csv"}
    stem = {_stem(f): c for f, c in zip(clips.file, clips["clip"], strict=True)}
    r = ratings[ratings.file.isin(stem)].copy()
    r["clip"] = r.file.map(stem)
    units = [g.label.tolist() for _, g in r.groupby("clip")]
    lo, hi = bootstrap_alpha(units)
    intended = clips.set_index("clip").mood
    r["intended"] = r["clip"].map(intended)
    out = {"n_raters": int(r.rater.nunique()), "n_rated_clips": int(r["clip"].nunique()),
           "ratings_per_clip_mean": float(r.groupby("clip").size().mean()),
           "alpha_nominal_4mood": krippendorff_alpha_nominal(units), "alpha_ci95": [lo, hi],
           "rater_vs_intended_acc": float((r.label == r.intended).mean())}
    # binary distress view (calm vs any upset mood), the decision that matters
    bin_units = [["calm" if x == "calm" else "upset" for x in u] for u in units]
    out["alpha_nominal_calm_vs_upset"] = krippendorff_alpha_nominal(bin_units)
    out["per_rater_acc_vs_intended"] = {str(k): float((g.label == g.intended).mean()) for k, g in r.groupby("rater")}
    if "lang" in clips:
        r["lang"] = r["clip"].map(clips.set_index("clip").lang)
        out["alpha_by_lang"] = {k: krippendorff_alpha_nominal([g2.label.tolist() for _, g2 in g.groupby("clip")])
                                for k, g in r.groupby("lang")}
    maj = r.groupby("clip").label.agg(lambda s: s.value_counts().index[0] if s.value_counts().iloc[0] > len(s) / 2 else None)
    out["_majority"] = maj.to_dict()
    return out


def score(root: Path, models: Path, work: Path) -> dict:
    from air.emote.benchmark import CHANNELS, extract
    from air.evaluation.judging import predict_corpus, score_block, uar

    clips = clip_table(root)
    if clips.empty:
        raise SystemExit(f"no recordings found under {root}")
    ratings = ratings_table(root)
    rep: dict = {"n_clips": int(len(clips)), "speakers": sorted(clips.speaker_name.unique()),
                 "languages": sorted(clips.lang.unique()),
                 "clips_per_mood": clips.mood.value_counts().to_dict(),
                 "sentences": sorted(clips.sentence.unique())}
    agr = agreement(clips, ratings)
    majority = agr.pop("_majority", {})
    rep["agreement"] = agr
    wav = to_wav(clips, work / "wav")
    for ch in ("clean", "telephone"):
        d = work / ch
        extract({"team": wav}, d, CHANNELS[ch])
        p = predict_corpus(d, "team", models)
        p = p.merge(clips[["clip", "lang", "mood", "speaker_name"]], on="clip", how="left")
        p.to_parquet(work / f"pred_{ch}.parquet")
        res = {"all": score_block(p)}
        for lang, g in p.groupby("lang"):
            res[f"lang={lang}"] = score_block(g)
        for spk, g in p.groupby("speaker_name"):
            res[f"speaker={spk}"] = score_block(g)
        # per mood: share flagged at the shipped de-escalate / handoff lines
        res["by_mood"] = {m: {"n": int(len(g)), "distress_median": float(g.w2v2_distress.median()),
                              "flagged@0.4": float((g.w2v2_distress >= 0.4).mean()),
                              "flagged@0.7": float((g.w2v2_distress >= 0.7).mean())}
                          for m, g in p[p.has_speech].groupby("mood")}
        # content invariance: the same sentence across moods; a text-only model sees identical input
        per_sent = {}
        for s, g in p[p.has_speech].groupby("sentence"):
            if g.distress.nunique() == 2:
                from sklearn.metrics import roc_auc_score
                per_sent[s] = float(roc_auc_score(g.distress, g.w2v2_distress))
        res["per_sentence_distress_auroc"] = per_sent
        res["text_only_baseline"] = ("identical words in every mood, so any transcript-only model gives the same "
                                     "score to all four moods of a sentence: AUROC 0.5, UAR = chance")
        if majority:
            pm = p[p.has_speech].copy()
            pm["majority"] = pm["clip"].map(majority)
            pm = pm[pm.majority.notna()]
            if len(pm):
                yb = (pm.majority != "calm").astype(int).to_numpy()
                res["vs_rater_majority"] = {
                    "n": int(len(pm)),
                    "distress_recall@0.4": float((pm.w2v2_distress[yb == 1] >= 0.4).mean()) if yb.any() else None,
                    "calm_false_alarm@0.4": float((pm.w2v2_distress[yb == 0] >= 0.4).mean()) if (yb == 0).any() else None,
                    "uar_4mood_via_detail": uar(
                        pm.majority.map({m: i for i, m in enumerate(MOODS)}).to_numpy(),
                        pm.w2v2_detail.map({0: 0, 2: 1, 1: 2, 3: 3, 4: 3}).to_numpy(), 4),
                }
        rep[ch] = res
    return rep


def render(rep: dict) -> str:
    def f(x, nd=3):
        return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"

    a = rep["agreement"]
    L = ["# Team recordings: Indian English + Indian language matched-text set", "",
         f"**Data.** {rep['n_clips']} clips, speakers {', '.join(rep['speakers'])}, languages "
         f"{', '.join(rep['languages'])}, sentences {len(rep['sentences'])}, moods {rep['clips_per_mood']}. "
         "Self-recorded role-play with written consent; acted moods, not real borrowers. Frozen model, nothing "
         "fitted on these clips.", "", "## Inter-annotator agreement", ""]
    if "alpha_nominal_4mood" in a:
        L += [f"- Krippendorff's alpha (nominal, 4 moods): **{f(a['alpha_nominal_4mood'])}** "
              f"(95% CI {f(a['alpha_ci95'][0])} to {f(a['alpha_ci95'][1])}), {a['n_raters']} raters, "
              f"{a['n_rated_clips']} clips, {a['ratings_per_clip_mean']:.1f} ratings per clip",
              f"- Alpha, calm vs upset: {f(a['alpha_nominal_calm_vs_upset'])}",
              f"- Raters agree with the intended mood: {a['rater_vs_intended_acc']:.1%}",
              "- Alpha by language: " + ", ".join(f"{k} {f(v)}" for k, v in a.get("alpha_by_lang", {}).items())]
    else:
        L.append("- No ratings file found.")
    for ch in ("clean", "telephone"):
        r = rep[ch]
        L += ["", f"## Model results ({ch})", "",
              "| Subset | Clips | Distress AUROC | Recall @0.4 | False alarm @0.4 | Recall @0.7 | False alarm @0.7 | UAR 3-state | UAR 5-state | CCC arousal | CCC valence |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in r.items():
            if not isinstance(v, dict) or "n_clips" not in v:
                continue
            L.append(f"| {k} | {v['n_clips']} | {f(v.get('distress_auroc'))} | {f(v.get('recall@thr0.4'))} | "
                     f"{f(v.get('far@thr0.4'))} | {f(v.get('recall@thr0.7'))} | {f(v.get('far@thr0.7'))} | "
                     f"{f(v.get('uar_3state'))} | {f(v.get('uar_5state'))} | {f(v.get('ccc_arousal'))} | {f(v.get('ccc_valence'))} |")
        L += ["", "By intended mood (share of clips at or above the shipped de-escalate 0.4 / handoff 0.7 lines):", "",
              "| Mood | Clips | Median distress | ≥0.4 | ≥0.7 |", "|---|---|---|---|---|"]
        for m, v in r["by_mood"].items():
            L.append(f"| {m} | {v['n']} | {f(v['distress_median'])} | {v['flagged@0.4']:.0%} | {v['flagged@0.7']:.0%} |")
        if r.get("per_sentence_distress_auroc"):
            vals = list(r["per_sentence_distress_auroc"].values())
            L += ["", f"Matched text: distress AUROC within each fixed sentence ranges {min(vals):.2f} to {max(vals):.2f} "
                  f"(mean {np.mean(vals):.2f}); a text-only model scores 0.50 by construction (same words in every mood)."]
        if "vs_rater_majority" in r:
            v = r["vs_rater_majority"]
            L.append(f"Against the raters' majority label ({v['n']} clips): distress recall @0.4 {f(v['distress_recall@0.4'])}, "
                     f"calm false alarm @0.4 {f(v['calm_false_alarm@0.4'])}, 4-mood UAR {f(v['uar_4mood_via_detail'])}.")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--models", type=Path, default=Path("models/emote"))
    ap.add_argument("--work", type=Path, default=Path("data/interim/team"))
    ap.add_argument("--out", type=Path, default=Path("eval"))
    a = ap.parse_args(argv)
    rep = score(a.root, a.models, a.work)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "team_recordings.json").write_text(json.dumps(rep, indent=2, default=str))
    md = render(rep)
    (a.out / "team_recordings.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
