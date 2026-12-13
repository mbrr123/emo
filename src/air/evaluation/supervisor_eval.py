"""Does the EMOTE supervisor help or hurt accuracy? Each action on and off, on the tuning sets only.

Sets (never the locked holdout in ``config/demo_holdout.yaml``; ``air.holdout.assert_clean`` checks):

- ``stitched``: the 40 stitched CREMA-D test-actor calls of ``air.forecast.collect --split test`` (same
  construction and seed). Per-tick distress AUROC (whole window inside one block, baseline ready),
  decision quality through the real safety controller + HAMILTON ranker (``air.evaluation.decisions``),
  and baseline contamination: the share of ticks committed to the baseline whose window held distress
  audio, and the share of the baseline memory that is distress audio, averaged over ticks (a re-anchor
  removes ticks after they were committed, so only the second can show its effect).
- ``noisy``: the same 40 calls with two stretches of white noise each (SNR -5..5 dB, 15-25 s), where
  the fallback action is meant to help.
- ``librispeech``: 24 LibriSpeech dev-clean speakers, 90 s of read neutral speech each (same calls as
  ``air.evaluation.calm_calls``): false alarms.

Conditions: ``off`` (no supervisor), each action alone, and all actions together, under
``policy: rules``: every candidate action is applied whenever its deterministic precondition holds,
``--lag`` call seconds after the check (the LLM's reply time). The LLM can only pick among those
candidates (or none), so this is the largest effect, good or bad, the LLM-driven supervisor can have.

wav2vec2 outputs are cached per audio window, so every condition sees identical encoder outputs and
the run takes one encoder pass per call.

    python -m air.evaluation.supervisor_eval --out eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from air.emote.eval_stream import label_at, stitch
from air.forecast.collect import state_at

PROVENANCE = ("Tuning sets only: 40 stitched CREMA-D test-actor calls (acted clips; stress test, not real "
              "calls), the same calls with added noise, and 24 LibriSpeech dev-clean speakers (read neutral "
              "speech). The locked holdout is not used.")
DISTRESS = ("agitated", "subdued_distress")


class CachedEncoder:
    """Wraps W2v2Encoder; identical audio -> identical (cached) output."""

    def __init__(self, enc) -> None:
        self.enc, self.cache, self.hits, self.misses = enc, {}, 0, 0

    def __call__(self, audio: np.ndarray):
        k = hashlib.blake2b(np.ascontiguousarray(audio, dtype=np.float32).tobytes(), digest_size=16).digest()
        out = self.cache.get(k)
        if out is None:
            self.misses += 1
            out = self.cache[k] = self.enc(audio)
        else:
            self.hits += 1
        return out


# ------------------------------------------------------------------------------------------- calls
def speech_clips(df: pd.DataFrame, cache: Path) -> set[str]:
    """Clips where the front end finds speech (as ``crema_egemaps.parquet`` would say), cached."""
    if cache.exists():
        return set(json.loads(cache.read_text()))
    from air.emote.extract import egemaps_rows

    eg = egemaps_rows(df[["clip", "path"]])
    ok = eg["clip"][eg.filter(like="__mean").notna().any(axis=1)].tolist()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(ok))
    return set(ok)


def stitched_calls(crema: Path, speakers: list[str], n_calls: int = 40, n_blocks: int = 8, seed: int = 8,
                   cache: Path = Path("data/interim/supervisor/crema_test_speech.json")):
    """Exactly ``air.forecast.collect.run``'s calls for ``--split test`` (seed 7 + 1)."""
    from air.emote.labels import load_crema

    df = load_crema(crema)
    df = df[df.speaker.isin(speakers)].copy()
    speech = speech_clips(df, cache)
    df["has_speech"] = df["clip"].isin(speech)
    rng = np.random.default_rng(seed)
    out = []
    for c in range(n_calls):
        spk = rng.choice(sorted(df.speaker.unique()))
        d = df[df.speaker == spk]
        rs = lambda: int(rng.integers(1 << 31))  # noqa: E731
        neu = d[(d.emotion == "neutral") & d.has_speech].sample(4, random_state=rs())
        blocks, used = [neu], set(neu.index)
        for _ in range(n_blocks):
            state = rng.choice(["calm", "agitated", "subdued_distress"])
            pool = d[(d.state == state) & d.has_speech & ~d.index.isin(used)]
            if len(pool) < 3:
                continue
            b = pool.sample(3, random_state=rs())
            used |= set(b.index)
            blocks.append(b)
        x, spans = stitch(blocks, rng)
        out.append((f"{spk}-{c}", str(spk), x, spans))
    return out


def add_noise(x: np.ndarray, rng: np.random.Generator, sr: int = 16_000) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Two stretches of white noise at SNR -5..5 dB relative to the call's speech level."""
    y = x.copy()
    level = float(np.sqrt(np.mean(x[np.abs(x) > 1e-2] ** 2))) if np.any(np.abs(x) > 1e-2) else 0.05
    dur = len(x) / sr
    iv = []
    for k in range(2):
        L = rng.uniform(15, 25)
        a = rng.uniform(k * dur / 2, max(k * dur / 2, (k + 1) * dur / 2 - L))
        snr = rng.uniform(-5, 5)
        i0, i1 = int(a * sr), min(len(x), int((a + L) * sr))
        y[i0:i1] += (rng.normal(0, 1, i1 - i0) * level * 10 ** (-snr / 20)).astype(np.float32)
        iv.append((a, a + L))
    return np.clip(y, -1, 1).astype(np.float32), iv


def libri_calls(root: Path, seconds: float = 90.0, max_calls: int = 24):
    """The calm_calls construction (rng seed 0), first ``max_calls`` speakers."""
    from air.evaluation.calm_calls import build_call, speaker_files

    rng = np.random.default_rng(0)
    spk = speaker_files(root)
    names = sorted(spk)[:max_calls]
    rng.permutation(len(names))  # calm_calls draws the fit/check split first; keep the same stream
    return [(f"ls_{n}", n, build_call(spk[n], seconds, rng), None) for n in names]


# ------------------------------------------------------------------------------------------- one call
def run_call(call: str, spk: str, x: np.ndarray, spans, tracker, fe, sup_cfg, noise_iv=None) -> list[dict]:
    from air.emote.supervisor import EmoteSupervisor

    fe.reset(call)
    tracker.reset()
    sup = EmoteSupervisor(sup_cfg, tracker, fe) if sup_cfg is not None else None
    hop = int(fe.cfg.hop_s * fe.cfg.sample_rate)
    rows = []
    for j in range(0, len(x) - hop + 1, hop):
        obs = fe.process_hop(x[j : j + hop])
        if sup is not None:
            sup.before_tick(obs.t)
        t0 = time.perf_counter()
        st = tracker.update(obs, fe.window_audio() if tracker.primary is not None else None)
        ms = (time.perf_counter() - t0) * 1e3
        fe.set_distress_feedback(tracker.baseline_feedback(st))
        if sup is not None:
            sup.after_tick(obs, st, ms)
        bu = getattr(fe, "last_baseline_update", None)
        committed = [] if bu is None else [ct for ct in bu.committed_t if ct is not None]
        row = {"call": call, "speaker": spk, "t": obs.t, "distress_prob": st.distress_prob,
               "confidence": st.confidence, "pred": st.state.value, "baseline_ready": st.baseline_ready,
               "backend": tracker.last_backend, "emote_state": st.model_dump_json(),
               "audio_reliability": obs.audio_reliability,
               "sup_fallback": bool(sup and tracker.overrides_active(obs.t)["fallback"]),
               "sup_low_conf": bool(sup and tracker.overrides_active(obs.t)["low_confidence"]),
               "baseline_committed": len(committed)}
        if noise_iv is not None:
            row["noisy"] = any(a <= obs.t - 2.5 <= b for a, b in noise_iv)
        if spans is not None:
            ws, _ = label_at(spans, obs.t - obs.window_s, obs.t)
            row["state_now"], row["state_window"] = state_at(spans, obs.t), ws

            def is_d(ct: float, w: float = obs.window_s) -> bool:
                return any(s in DISTRESS and a < ct and ct - w < b for a, b, s, _ in spans)

            row["baseline_committed_distress"] = sum(1 for ct in committed if is_d(ct))
            mem = [ct for ct in fe.baseline.committed_times() if ct is not None]
            row["baseline_size"] = len(mem)
            row["baseline_mem_distress"] = sum(1 for ct in mem if is_d(ct))
        else:
            row["state_now"] = row["state_window"] = "calm"
        rows.append(row)
    if sup is not None:
        rows[-1]["sup_applied"] = json.dumps(sup.stats.applied)
        rows[-1]["sup_purged"] = sup.stats.purged_ticks
    return rows


# ------------------------------------------------------------------------------------------- metrics
def auroc(r: pd.DataFrame) -> float | None:
    from sklearn.metrics import roc_auc_score

    lab = r[r.state_window.notna() & r.baseline_ready]
    y = lab.state_window.isin(DISTRESS).astype(int)
    return float(roc_auc_score(y, lab.distress_prob)) if y.nunique() == 2 else None


def stitched_metrics(r: pd.DataFrame) -> dict:
    from air.evaluation.decisions import metrics, replay
    from air.hamilton import load_config as load_h
    from air.safety import load_config as load_s

    dec = metrics(replay(r, "emote", load_h(), load_s()))
    com = r.baseline_committed.sum()
    mem = r[r.baseline_size > 0]
    out = {"auroc": auroc(r),
           "pressure_on_distress": dec["pressure_on_distress"], "false_handoff_calls": dec["false_handoff_calls"],
           "calm_intro_normal": dec["calm_intro_normal_mode_share"], "median_s_to_protect": dec["median_s_to_protect"],
           "calls_with_handoff": dec["calls_with_handoff"],
           "committed_distress_share": float(r.baseline_committed_distress.sum() / com) if com else None,
           "baseline_mem_distress_share": float((mem.baseline_mem_distress / mem.baseline_size).mean()) if len(mem) else None,
           "uncertain_share": float((r.pred == "uncertain").mean()),
           "fallback_tick_share": float(r.sup_fallback.mean()), "low_conf_tick_share": float(r.sup_low_conf.mean())}
    if "noisy" in r:
        nz = r[r.noisy]
        out["auroc_noisy_ticks"] = auroc(nz)
        out["auroc_clean_ticks"] = auroc(r[~r.noisy])
    return out


def libri_metrics(r: pd.DataFrame) -> dict:
    from air.evaluation.decisions import replay
    from air.hamilton import load_config as load_h
    from air.safety import load_config as load_s

    d = replay(r, "emote", load_h(), load_s())
    ho = d.groupby("call").apply(lambda g: (g["mode"] == "handoff").any(), include_groups=False)
    return {"normal_share": float((d["mode"] == "normal").mean()),
            "deescalate_share": float((d["mode"] == "deescalate").mean()),
            "calls_handed_off": float(ho.mean()), "continue_share": float((d.executed == "continue").mean()),
            "distress_p90": float(r.distress_prob.quantile(0.9)),
            "fallback_tick_share": float(r.sup_fallback.mean()), "low_conf_tick_share": float(r.sup_low_conf.mean())}


# ------------------------------------------------------------------------------------------- main
CONDITIONS = {"off": None, "use_fallback": ("use_fallback",), "reanchor_baseline": ("reanchor_baseline",),
              "mark_low_confidence": ("mark_low_confidence",),
              "all": ("use_fallback", "reanchor_baseline", "mark_low_confidence")}


def main(argv: list[str] | None = None) -> None:
    from air.audio import FrontEnd, load_config
    from air.emote.model import EmoteTracker
    from air.emote.supervisor import load_config as load_sup
    from air.holdout import assert_clean

    ap = argparse.ArgumentParser()
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--libri", type=Path, default=Path("data/raw/librispeech/LibriSpeech/dev-clean"))
    ap.add_argument("--report", type=Path, default=Path("eval/emote_report.json"))
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--calls", type=int, default=40)
    ap.add_argument("--lag", type=float, default=10.0, help="call seconds from check to action (LLM reply time)")
    ap.add_argument("--sets", nargs="+", default=["stitched", "noisy", "librispeech"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--save-ticks", type=Path, default=Path("data/interim/supervisor"))
    a = ap.parse_args(argv)

    speakers = json.loads(a.report.read_text())["split"]["test_speaker_ids"]
    assert_clean(speakers)
    tracker, fe = EmoteTracker.load(), FrontEnd("x", load_config())
    if tracker.encoder is not None:
        tracker.encoder = CachedEncoder(tracker.encoder)
    base = load_sup(policy="rules", rules_lag_s=a.lag)
    sets: dict[str, list] = {}
    if "stitched" in a.sets or "noisy" in a.sets:
        st = stitched_calls(a.crema, speakers, a.calls)
        if "stitched" in a.sets:
            sets["stitched"] = [(c, s, x, sp, None) for c, s, x, sp in st]
        if "noisy" in a.sets:
            rng = np.random.default_rng(123)
            sets["noisy"] = []
            for c, s, x, sp in st:
                y, iv = add_noise(x, rng)
                sets["noisy"].append((c + "-noisy", s, y, sp, iv))
    if "librispeech" in a.sets:
        sets["librispeech"] = [(c, s, x, None, None) for c, s, x, _ in libri_calls(a.libri)]

    rep: dict = {"provenance": PROVENANCE, "lag_s": a.lag, "config": base.model_dump(), "results": {}}
    a.save_ticks.mkdir(parents=True, exist_ok=True)
    for name, calls in sets.items():
        rep["results"][name] = {}
        for cond in a.conditions:
            t0 = time.time()
            cfg = None if CONDITIONS[cond] is None else base.with_actions(*CONDITIONS[cond])
            rows = []
            for c, s, x, sp, iv in calls:
                rows += run_call(c, s, x, sp, tracker, fe, cfg, iv)
            r = pd.DataFrame(rows)
            r.to_parquet(a.save_ticks / f"{name}_{cond}.parquet")
            m = libri_metrics(r) if name == "librispeech" else stitched_metrics(r)
            applied: dict[str, int] = {}
            for v in r.get("sup_applied", pd.Series(dtype=object)).dropna():
                for k, n in json.loads(v).items():
                    applied[k] = applied.get(k, 0) + n
            m["actions_applied"] = applied
            rep["results"][name][cond] = m
            print(name, cond, f"{time.time() - t0:.0f}s", json.dumps(m), flush=True)
            (a.out / "supervisor_report.json").write_text(json.dumps(rep, indent=2))
    (a.out / "supervisor_report.md").write_text(render(rep))


FMT = {"auroc": ("Distress AUROC", "{:.3f}"), "auroc_noisy_ticks": ("AUROC in noise", "{:.3f}"),
       "pressure_on_distress": ("Continue while distressed", "{:.1%}"),
       "false_handoff_calls": ("Handed off before any distress", "{:.0%}"),
       "calm_intro_normal": ("Calm intro: normal mode", "{:.1%}"),
       "median_s_to_protect": ("Median s to protect", "{:.1f}"),
       "committed_distress_share": ("Baseline commits with distress", "{:.1%}"),
       "baseline_mem_distress_share": ("Baseline memory that is distress", "{:.1%}"),
       "normal_share": ("Normal share", "{:.1%}"), "deescalate_share": ("De-escalate share", "{:.1%}"),
       "calls_handed_off": ("Calls handed off", "{:.0%}"), "continue_share": ("Continue executed", "{:.1%}"), "distress_p90": ("Distress p90", "{:.2f}"),
       "fallback_tick_share": ("Ticks on fallback", "{:.1%}"), "low_conf_tick_share": ("Ticks marked low-conf", "{:.1%}")}


def render(rep: dict) -> str:
    L = ["# EMOTE supervisor: effect on accuracy", "", f"**Data provenance.** {rep['provenance']}", "",
         f"Every condition uses `policy: rules`: each enabled action is applied whenever its deterministic "
         f"precondition holds, {rep['lag_s']:.0f} call seconds after the check (the LLM's reply time). The LLM "
         "can only choose among these candidates or decline, so these rows bound what the live supervisor can do.", ""]
    for name, conds in rep["results"].items():
        keys = [k for k in FMT if any(k in m for m in conds.values())]
        L += [f"## {name}", "", "| Condition | " + " | ".join(FMT[k][0] for k in keys) + " | Actions applied |",
              "|---|" + "---|" * (len(keys) + 1)]
        for cond, m in conds.items():
            cells = [("–" if m.get(k) is None else FMT[k][1].format(m[k])) for k in keys]
            L.append(f"| {cond} | " + " | ".join(cells) + f" | {m.get('actions_applied') or {}} |")
        L.append("")
    if rep.get("verdict"):
        L += ["## What ships", ""] + [f"- {v}" for v in rep["verdict"]] + [""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
