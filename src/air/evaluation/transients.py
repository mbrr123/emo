"""One-off noises: do coughs, bangs, clicks or a laugh make the stack act?

Takes calm calls (LibriSpeech dev-clean, the calm_calls construction) and stitched CREMA-D calls with
real distress blocks (the supervisor_eval / forecast.collect construction), and injects short
transient sounds from ESC-50 (coughing, sneezing, laughing, door knock, glass breaking, mouse click,
clapping, can opening) about every 8-16 s, loud (SNR -5..+5 dB against the call's speech level), on top
of speech or in pauses. Each call runs clean and with transients through FrontEnd -> EmoteTracker ->
SafetyController -> HAMILTON (ranker), exactly as live in fast replay.

An event "caused" an action if, in the 8 s after it starts, the transient version enters de-escalate,
hands off or starts slowing down while the clean version at the same tick does not.

ESC-50 (K. Piczak, CC BY-NC 3.0) is used here as test material only.

    python -m air.evaluation.transients --esc /path/to/esc50_parquets --out eval
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

CATS = ("coughing", "sneezing", "laughing", "door_wood_knock", "glass_breaking", "mouse_click", "clapping",
        "can_opening")
WINDOW_S = 8.0


def load_events(esc: Path, sr: int = 16_000, max_s: float = 1.5) -> list[tuple[str, np.ndarray]]:
    """ESC-50 clips of the transient categories, trimmed to their loudest ``max_s`` seconds."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    out = []
    for f in sorted(esc.glob("*.parquet")):
        t = pq.read_table(f, columns=["category", "audio"]).to_pandas()
        for cat, au in zip(t.category, t.audio, strict=True):
            if cat not in CATS:
                continue
            x, r = sf.read(io.BytesIO(au["bytes"]), dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if r != sr:
                x = resample_poly(x, sr, r).astype(np.float32)
            n = int(max_s * sr)
            if len(x) > n:  # loudest stretch
                e = np.convolve(x**2, np.ones(n, dtype=np.float32), "valid")
                i = int(np.argmax(e))
                x = x[i : i + n]
            # drop near-silent edges
            env = np.abs(x) > 0.05 * np.abs(x).max()
            if env.any():
                a, b = int(np.argmax(env)), len(x) - int(np.argmax(env[::-1]))
                x = x[a:b]
            if len(x) > sr // 20:
                out.append((cat, x.astype(np.float32)))
    return out


def inject(x: np.ndarray, events, rng: np.random.Generator, sr: int = 16_000):
    """Transients every 8-16 s at SNR -5..+5 dB (event RMS vs the call's speech RMS)."""
    y = x.copy()
    level = float(np.sqrt(np.mean(x[np.abs(x) > 1e-2] ** 2))) if np.any(np.abs(x) > 1e-2) else 0.05
    t, placed = rng.uniform(6, 12), []
    dur = len(x) / sr
    while t < dur - 2:
        cat, e = events[int(rng.integers(len(events)))]
        rms = float(np.sqrt(np.mean(e**2))) + 1e-9
        snr = rng.uniform(-5, 5)
        g = level * 10 ** (-snr / 20) / rms
        i0 = int(t * sr)
        i1 = min(len(y), i0 + len(e))
        y[i0:i1] += g * e[: i1 - i0]
        placed.append({"t": t, "end": t + (i1 - i0) / sr, "cat": cat, "snr_db": snr})
        t += rng.uniform(8, 16)
    return np.clip(y, -1, 1).astype(np.float32), placed


def run_call(x: np.ndarray, call: str, spans, tracker, fe) -> pd.DataFrame:
    from air.evaluation.decisions import script_step
    from air.evaluation.supervisor_eval import state_at
    from air.hamilton import Hamilton
    from air.safety import SafetyController

    fe.reset(call)
    tracker.reset()
    ctl = SafetyController(call_id=call, now=0.0)
    ham = Hamilton(use_configured_backend=False)
    hop = int(fe.cfg.hop_s * fe.cfg.sample_rate)
    rows = []
    for j in range(0, len(x) - hop + 1, hop):
        obs = fe.process_hop(x[j : j + hop])
        st = tracker.update(obs, fe.window_audio() if tracker.primary is not None else None)
        fe.set_distress_feedback(tracker.baseline_feedback(st))
        ctl.observe(st, obs.t)
        d = ctl.tick(obs.t)
        out = ham.step(d, st, script_step(obs.t))
        rows.append({"call": call, "t": round(obs.t, 2), "distress_prob": st.distress_prob,
                     "confidence": st.confidence, "reliability": obs.audio_reliability,
                     "mode": d.mode.value, "rule": d.rule.value, "executed": out.executed.value,
                     "true": "calm" if spans is None else state_at(spans, obs.t)})
    return pd.DataFrame(rows)


def compare(clean: pd.DataFrame, noisy: pd.DataFrame, events: list[dict]) -> dict:
    """Per-event attribution and call-level deltas for one call."""
    m = clean.merge(noisy, on=["call", "t"], suffixes=("_c", "_n"))
    caused = []
    for ev in events:
        w = m[(m.t >= ev["t"]) & (m.t < ev["t"] + WINDOW_S)]
        new_mode = ((w.mode_n != "normal") & (w.mode_c == "normal")).any()
        new_handoff = ((w.mode_n == "handoff") & (w.mode_c != "handoff")).any()
        new_slow = ((w.executed_n.isin(["slow_down_empathise", "human_handoff"]))
                    & (w.executed_c == "continue")).any()
        caused.append({**ev, "mode_change": bool(new_mode), "handoff": bool(new_handoff), "slow_down": bool(new_slow),
                       "distress_jump": float((w.distress_prob_n - w.distress_prob_c).max()) if len(w) else 0.0,
                       "during_distress": bool((w.true_c != "calm").any())})
    return {"events": caused,
            "handoff_clean": bool((clean["mode"] == "handoff").any()),
            "handoff_noisy": bool((noisy["mode"] == "handoff").any())}


def summarize(res: list[dict], clean: pd.DataFrame, noisy: pd.DataFrame) -> dict:
    ev = pd.DataFrame([e for r in res for e in r["events"]])
    calm_ev = ev[~ev.during_distress]
    from air.evaluation.decisions import metrics as dm

    def dec(df: pd.DataFrame) -> dict:
        d = df.rename(columns={})
        return {"normal_share": float((d["mode"] == "normal").mean()),
                "deescalate_share": float((d["mode"] == "deescalate").mean()),
                "calls_handed_off": float(d.groupby("call")["mode"].apply(lambda s: (s == "handoff").any()).mean()),
                "continue_share": float((d.executed == "continue").mean())}

    out = {
        "calls": len(res), "events": len(ev), "events_in_calm_speech": len(calm_ev),
        "events_causing_mode_change": int(calm_ev.mode_change.sum()),
        "events_causing_slow_down": int(calm_ev.slow_down.sum()),
        "events_causing_handoff": int(calm_ev.handoff.sum()),
        "share_events_causing_any": float((calm_ev.mode_change | calm_ev.slow_down | calm_ev.handoff).mean())
        if len(calm_ev) else None,
        "median_distress_jump": float(calm_ev.distress_jump.median()) if len(calm_ev) else None,
        "p90_distress_jump": float(calm_ev.distress_jump.quantile(0.9)) if len(calm_ev) else None,
        "calls_handed_off_clean": int(sum(r["handoff_clean"] for r in res)),
        "calls_handed_off_noisy": int(sum(r["handoff_noisy"] for r in res)),
        "clean": dec(clean), "noisy": dec(noisy),
        "by_category": {c: {"n": int(len(g)), "any_action": int((g.mode_change | g.slow_down | g.handoff).sum())}
                        for c, g in calm_ev.groupby("cat")},
    }
    if (clean.true != "calm").any():
        out["decisions_clean"] = dm(clean.assign(speaker=clean.call, proposed=None))
        out["decisions_noisy"] = dm(noisy.assign(speaker=noisy.call, proposed=None))
    return out


def main(argv: list[str] | None = None) -> None:
    from air.audio import FrontEnd, load_config
    from air.emote.model import EmoteTracker
    from air.evaluation.supervisor_eval import libri_calls, stitched_calls

    ap = argparse.ArgumentParser()
    ap.add_argument("--esc", type=Path, required=True)
    ap.add_argument("--crema", type=Path, default=Path("data/raw/crema-d"))
    ap.add_argument("--libri", type=Path, default=Path("data/raw/librispeech/LibriSpeech/dev-clean"))
    ap.add_argument("--report", type=Path, default=Path("eval/emote_report.json"))
    ap.add_argument("--stitched", type=int, default=20)
    ap.add_argument("--calm", type=int, default=24)
    ap.add_argument("--out", type=Path, default=Path("eval"))
    a = ap.parse_args(argv)
    events = load_events(a.esc)
    print(f"{len(events)} transient clips", flush=True)
    tracker, fe = EmoteTracker.load(), FrontEnd("x", load_config())
    speakers = json.loads(a.report.read_text())["split"]["test_speaker_ids"]
    sets = {"calm_librispeech": [(c, x, None) for c, _, x, _ in libri_calls(a.libri, max_calls=a.calm)],
            "stitched_crema": [(c, x, sp) for c, _, x, sp in stitched_calls(a.crema, speakers, 40)[: a.stitched]]}
    rng = np.random.default_rng(2026)
    rep: dict = {"window_s": WINDOW_S, "categories": list(CATS), "sets": {}}
    all_rows = []
    for name, calls in sets.items():
        res, cl, nz = [], [], []
        for call, x, spans in calls:
            y, placed = inject(x, events, rng)
            c = run_call(x, call, spans, tracker, fe)
            n = run_call(y, call, spans, tracker, fe)
            res.append(compare(c, n, placed))
            cl.append(c)
            nz.append(n)
            all_rows += [c.assign(set=name, version="clean"), n.assign(set=name, version="transients")]
            print(name, call, "done", flush=True)
        rep["sets"][name] = summarize(res, pd.concat(cl), pd.concat(nz))
        rep["sets"][name]["event_list"] = [e for r in res for e in r["events"]]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "transients_report.json").write_text(json.dumps(rep, indent=2, default=float))
    pd.concat(all_rows).to_parquet(a.out / "transients_ticks.parquet")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "event_list"} for k, v in rep["sets"].items()},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
