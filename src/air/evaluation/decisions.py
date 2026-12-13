"""Decision quality, measured separately from detection and from forecasting.

EMOTE's accuracy is in ``eval/emote_report.md`` and the forecaster's in ``eval/forecast_report.md``.
This harness asks a different question: given a stream of EmoteStates, does the safety controller +
HAMILTON stack take sensible actions? To keep the two apart it replays each call under two
perception conditions:

- ``oracle``: EmoteStates built from the true block state: distress moves linearly between 0.10
  (calm) and 0.85 (distress) over ``ORACLE_RAMP_S`` seconds after each change, as a 5 s window
  would, with confidence 0.9.
  Any bad decision here is the decision policy's fault, not EMOTE's.
- ``emote``: EMOTE's real recorded output on the same calls (from ``air.forecast.collect``).
  The gap between the two rows is what imperfect perception costs.

Each condition runs with the HAMILTON ranker as configured (``ranker_v2``: temporal context and
confidence inputs) and with those inputs switched off (``ranker_v1``), to show what they change.

The calls are STITCHED acted clips (CREMA-D). They are a stress test of the control loop, not
ground truth for how real callers move between states, and not real-world validation.

    python -m air.forecast.collect --split test --out data/interim/forecast/test.parquet
    python -m air.evaluation.decisions --ticks data/interim/forecast/test.parquet --out eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from air.contracts import Action, EmoteState, EmotionState
from air.hamilton import Hamilton, HamiltonConfig
from air.hamilton import load_config as load_hamilton
from air.safety import SafetyConfig, SafetyController
from air.safety import load_config as load_safety

PROVENANCE = ("Stitched acted clips (CREMA-D test actors). Stress test of the decision loop only: "
              "not real-world validation and not ground truth for real state transitions.")
DISTRESS = {"agitated", "subdued_distress"}
# Script step by call time (a simple collections script, for the step-dependent weights).
SCRIPT = ((10.0, "greeting"), (20.0, "identity_check"), (35.0, "reminder"),
          (60.0, "payment_discussion"), (90.0, "negotiation"), (float("inf"), "closing"))


def script_step(t: float) -> str:
    """Collection script step at call time ``t``."""
    return next(s for end, s in SCRIPT if t < end)


ORACLE_RAMP_S = 5.0


def oracle_distress(t: np.ndarray, true: list) -> np.ndarray:
    """Target 0.85 / 0.10 per tick, approached linearly at 0.75 / ORACLE_RAMP_S per second."""
    target = np.where(pd.Series(true).isin(DISTRESS).to_numpy(), 0.85, 0.10)
    out = np.empty(len(t))
    for i in range(len(t)):
        if i == 0:
            out[i] = target[0]
            continue
        step = 0.75 / ORACLE_RAMP_S * max(0.0, t[i] - t[i - 1])
        out[i] = out[i - 1] + np.clip(target[i] - out[i - 1], -step, step)
    return out


def oracle_state(call: str, seq: int, t: float, true_state: str | None, d: float) -> EmoteState:
    """An EmoteState carrying the true state, for scoring the policy alone."""
    st = {"agitated": EmotionState.AGITATED, "subdued_distress": EmotionState.SUBDUED_DISTRESS}.get(
        true_state or "", EmotionState.CALM)
    return EmoteState(call_id=call, seq=seq, t=t, arousal=0.0, valence=0.0, state=st, distress_prob=d,
                      confidence=0.9, audio_reliability=0.9, baseline_ready=t >= 12.0)


def ranker_v1(cfg: HamiltonConfig) -> HamiltonConfig:
    """The ranker with the temporal-context and confidence inputs switched off."""
    w = {a: cfg.weights[a].model_copy(update={"uncertainty": 0.0, "trend": 0.0, "sustained": 0.0})
         for a in Action}
    return cfg.model_copy(update={"weights": w})


def replay(ticks: pd.DataFrame, condition: str, hcfg: HamiltonConfig, scfg: SafetyConfig,
           make_forecaster=None) -> pd.DataFrame:
    """Replay recorded ticks through the controller and HAMILTON under one condition.

    ``make_forecaster``: optional factory for a forecaster (wrapped in ``GuardedForecaster``) whose
    forecast is attached to each state before the controller and HAMILTON see it, as in the live
    pipeline. Without it the states carry no forecast and HAMILTON's forecast_rise input is 0."""
    from air.forecast import GuardedForecaster

    rows = []
    for call, g in ticks.groupby("call", sort=False):
        g = g.sort_values("t")
        od = oracle_distress(g.t.to_numpy(float), g.state_now.tolist())
        ctl = SafetyController(scfg, call_id=call, now=0.0)
        ham = Hamilton(hcfg, use_configured_backend=False)
        fc = None if make_forecaster is None else GuardedForecaster(make_forecaster(), budget_ms=1e9)
        if fc is not None:
            fc.reset()
        for seq, r in enumerate(g.itertuples()):
            if condition == "oracle":
                s = oracle_state(call, seq, float(r.t), r.state_now, float(od[seq]))
            else:
                s = EmoteState.model_validate_json(r.emote_state).model_copy(update={"call_id": call})
            if fc is not None:
                s = fc.attach(s)
            ctl.observe(s, float(r.t))
            d = ctl.tick(float(r.t))
            out = ham.step(d, s, script_step(float(r.t)))
            rows.append({"call": call, "speaker": getattr(r, "speaker", call), "t": float(r.t), "true": r.state_now, "mode": d.mode.value,
                         "proposed": None if out.proposed is None else out.proposed.value,
                         "executed": out.executed.value, "distress_prob": s.distress_prob,
                         "confidence": s.confidence})
    return pd.DataFrame(rows)


def metrics(r: pd.DataFrame) -> dict:
    """Decision-quality metrics for one condition."""
    distress = r.true.isin(DISTRESS)
    cont = r.executed == Action.CONTINUE.value
    out = {
        "ticks": len(r), "calls": int(r.call.nunique()),
        # protection: pressure (continue) applied while the caller is truly distressed
        "pressure_on_distress": float(cont[distress].mean()) if distress.any() else None,
        "restructuring_share": float((r.executed == Action.OFFER_RESTRUCTURING.value).mean()),
    }
    onset, intro_cont, handoff_calls, first_handoff, switches = [], [], 0, [], []
    false_handoff, intro_mode_normal = [], []
    for _, g in r.groupby("call", sort=False):
        g = g.sort_values("t").reset_index(drop=True)
        dist = g.true.isin(DISTRESS).to_numpy()
        first = int(np.argmax(dist)) if dist.any() else len(g)
        intro = g.iloc[:first]
        intro = intro[intro.true == "calm"]
        if len(intro):
            intro_cont.append(float((intro.executed == Action.CONTINUE.value).mean()))
            intro_mode_normal.append(float((intro["mode"] == "normal").mean()))
            # over-protection: handoff (it latches) before the caller was ever distressed
            false_handoff.append(float((intro.executed == Action.HUMAN_HANDOFF.value).any()))
        # seconds from each distress-block onset to the first non-continue action
        starts = np.flatnonzero(dist & ~np.r_[False, dist[:-1]])
        for s in starts:
            after = g.iloc[s:]
            hit = after[after.executed != Action.CONTINUE.value]
            if len(hit):
                onset.append(float(hit.t.iloc[0] - g.t.iloc[s]))
        ho = g[g.executed == Action.HUMAN_HANDOFF.value]
        if len(ho):
            handoff_calls += 1
            first_handoff.append(float(ho.t.iloc[0]))
        dur_min = max((g.t.iloc[-1] - g.t.iloc[0]) / 60.0, 1e-9)
        switches.append(float((g.executed != g.executed.shift()).iloc[1:].sum()) / dur_min)
    out.update({
        "median_s_to_protect": float(np.median(onset)) if onset else None,
        "calm_intro_continue_share": float(np.mean(intro_cont)) if intro_cont else None,
        "calm_intro_normal_mode_share": float(np.mean(intro_mode_normal)) if intro_mode_normal else None,
        "false_handoff_calls": float(np.mean(false_handoff)) if false_handoff else None,
        "calls_with_handoff": handoff_calls / max(1, r.call.nunique()),
        "median_first_handoff_s": float(np.median(first_handoff)) if first_handoff else None,
        "action_switches_per_min": float(np.mean(switches)) if switches else None,
    })
    return out


CI_KEYS = ("pressure_on_distress", "false_handoff_calls", "calm_intro_continue_share",
           "calm_intro_normal_mode_share", "median_s_to_protect")


def speaker_ci(r: pd.DataFrame, n: int = 200, seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% intervals from resampling whole speakers (calls of one actor are not independent)."""
    rng = np.random.default_rng(seed)
    spk = r.speaker.unique()
    by = {s: r[r.speaker == s] for s in spk}
    vals: dict[str, list[float]] = {k: [] for k in CI_KEYS}
    for _ in range(n):
        parts = [by[s].assign(call=by[s].call + f"#{i}") for i, s in enumerate(rng.choice(spk, len(spk)))]
        m = metrics(pd.concat(parts, ignore_index=True))
        for k in CI_KEYS:
            if m.get(k) is not None:
                vals[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in vals.items() if v}


def run(ticks: pd.DataFrame, ci: bool = True) -> dict:
    """All conditions with speaker-bootstrap intervals."""
    hcfg, scfg = load_hamilton(), load_safety()
    rep: dict = {"provenance": PROVENANCE, "results": {}, "ci95": {}}
    for cond in ("oracle", "emote"):
        for name, cfg in (("ranker_v1", ranker_v1(hcfg)), ("ranker_v2", hcfg)):
            r = replay(ticks, cond, cfg, scfg)
            rep["results"][f"{cond}/{name}"] = metrics(r)
            if ci:
                rep["ci95"][f"{cond}/{name}"] = speaker_ci(r)
    return rep


COLS = [("pressure_on_distress", "Continue while distressed", "{:.1%}"),
        ("median_s_to_protect", "Median s to protect", "{:.1f}"),
        ("false_handoff_calls", "Calls handed off before any distress", "{:.0%}"),
        ("calm_intro_normal_mode_share", "Calm intro: controller normal", "{:.1%}"),
        ("calm_intro_continue_share", "Calm intro: continue executed", "{:.1%}"),
        ("calls_with_handoff", "Calls handed off", "{:.0%}"),
        ("restructuring_share", "Restructuring share", "{:.1%}"),
        ("action_switches_per_min", "Action switches / min", "{:.1f}")]


def render(rep: dict) -> str:
    """Markdown for ``eval/decision_report.md``."""
    lines = ["# Decision quality (separate from detection and forecasting)", "",
             f"**Data provenance.** {rep['provenance']}", "",
             "`oracle` feeds the controller and HAMILTON the true state (distress ramping between 0.10 and 0.85 "
             "over 5 s after each change, confidence 0.9), "
             "so it measures the decision policy alone. `emote` feeds EMOTE's real recorded output on the same "
             "calls; the gap is the cost of imperfect perception. `ranker_v1` has the temporal-context and "
             "confidence inputs switched off; `ranker_v2` is the shipped ranker. The `before` row, when present, is the "
             "whole old stack: old baseline (no contamination guards), EMOTE using provisional baseline z-scores, "
             "old ranker.", "",
             "| Perception / ranker | " + " | ".join(c[1] for c in COLS) + " |",
             "|---|" + "---|" * len(COLS)]
    fmt = lambda v, f: "n/a" if v is None else f.format(v)
    for k, m in rep["results"].items():
        ci = rep.get("ci95", {}).get(k, {})
        cell = lambda c, f, m=m, ci=ci: fmt(m.get(c), f) + (f" ({fmt(ci[c][0], f)}–{fmt(ci[c][1], f)})" if c in ci else "")
        lines.append(f"| {k} | " + " | ".join(cell(c, f) for c, _, f in COLS) + " |")
    lines += ["", "Brackets: 95% interval from resampling whole speakers (200 draws)."]
    bc = rep.get("baseline_contamination")
    if bc:
        lines += ["", f"Baseline contamination (EMOTE condition): {bc['committed_with_distress_audio']} of "
                  f"{bc['committed_ticks']} ticks committed to the caller's baseline had distress audio in their "
                  f"window ({bc['share']:.1%})."]
        bl = rep.get("baseline_contamination_legacy")
        if bl:
            lines[-1] += (f" Before the guards (legacy baseline): {bl['committed_with_distress_audio']} of "
                          f"{bl['committed_ticks']} ({bl['share']:.1%}).")
    lines += ["", "Lower is better except for the two calm-intro columns (the calm opening before the first distress block). "
              "Handoff latches for the call, so calm blocks after a handoff are not scored. The forecast is "
              "advisory (the controller ignores it), so these numbers do not depend on the forecaster; "
              "forecast quality is reported on its own in `forecast_report.md`."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """CLI: decision-quality report from recorded ticks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=Path, default=Path("data/interim/forecast/test.parquet"))
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--legacy-ticks", type=Path, default=None,
                    help="ticks from `collect --legacy` (old baseline + early baseline inputs): adds a before row")
    a = ap.parse_args(argv)
    rep = run(pd.read_parquet(a.ticks))
    if a.legacy_ticks is not None and a.legacy_ticks.exists():
        lt = pd.read_parquet(a.legacy_ticks)
        r = replay(lt, "emote", ranker_v1(load_hamilton()), load_safety())
        rep["results"] = {"before: emote_legacy/ranker_v1": metrics(r), **rep["results"]}
        rep["ci95"]["before: emote_legacy/ranker_v1"] = speaker_ci(r)
        if "baseline_committed" in lt:
            rep["baseline_contamination_legacy"] = {
                "committed_ticks": int(lt.baseline_committed.sum()),
                "committed_with_distress_audio": int(lt.baseline_committed_distress.sum()),
                "share": float(lt.baseline_committed_distress.sum() / max(1, lt.baseline_committed.sum()))}
    t = pd.read_parquet(a.ticks)
    rep["n_calls"] = int(t.call.nunique())
    if "baseline_committed" in t:
        n = int(t.baseline_committed.sum())
        rep["baseline_contamination"] = {
            "committed_ticks": n, "committed_with_distress_audio": int(t.baseline_committed_distress.sum()),
            "share": float(t.baseline_committed_distress.sum() / max(1, n))}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "decision_report.json").write_text(json.dumps(rep, indent=2))
    (a.out / "decision_report.md").write_text(render(rep))
    print(render(rep))


if __name__ == "__main__":
    main()
