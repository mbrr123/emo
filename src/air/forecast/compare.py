"""With/without comparison: does the fallback forecaster change AIR's detection or protection?

Replays EMOTE's recorded per-second output on held-out stitched calls (CREMA-D test actors, never
used to train EMOTE or fit the forecaster) through the safety controller under four set-ups:

    off           no forecaster (reference)
    advisory      guarded particle filter attached, controller forecast_policy=advisory (shipped)
    deescalate    guarded particle filter attached, controller forecast_policy=deescalate_only
    crashing      a forecaster that raises every tick, guarded, controller advisory

and reports EMOTE's detection metrics, safety outcomes against the true state, agreement with
``off``, and, separately, forecast quality versus simple baselines plus a held-out check of the fitted
observation model.

    python -m air.forecast.compare --test data/interim/forecast/test.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import brier_score_loss, roc_auc_score

from air.contracts import EmoteState, Mode
from air.forecast import (
    STATES,
    DualForecaster,
    EwmaForecaster,
    ForecastParams,
    GuardedForecaster,
    ParticleForecaster,
    PersistenceForecaster,
    load_params,
)
from air.forecast.fit import obs_matrix, usable
from air.safety import SafetyConfig, SafetyController, load_config

DISTRESS = {"agitated", "subdued_distress"}
HORIZONS = (5, 15, 30)


class _Crash:
    def reset(self) -> None:
        pass

    def update(self, state: EmoteState | None, t: float) -> None:
        raise RuntimeError("injected forecaster crash")


def replay(calls: dict[str, list[EmoteState]], make_fc, safety: SafetyConfig) -> pd.DataFrame:
    """Replay EMOTE output through the controller with a given forecaster set-up."""
    rows = []
    for call, states in calls.items():
        g = make_fc()
        if g is not None:
            g.reset()
        ctl = SafetyController(safety, call_id=states[0].call_id, now=0.0)
        for s in states:
            s2 = s if g is None else g.attach(s)
            ctl.observe(s2, s.t)
            d = ctl.tick(s.t)
            fc = s2.forecast
            rows.append({"call": call, "t": s.t, "distress_prob": s2.distress_prob, "mode": d.mode.value,
                         **({f"fc_{h}": getattr(fc, f"p_distress_{h}s") for h in HORIZONS} if fc else {})})
    return pd.DataFrame(rows)


def future_distress(spans: list, t: float, h: float) -> bool:
    """True if any distress block overlaps (t, t + h)."""
    return any(s in DISTRESS and a < t + h and b > t for a, b, s in spans)


def safety_metrics(r: pd.DataFrame, ticks: pd.DataFrame, spans: dict) -> dict:
    """Protection metrics for one set-up (blocks never protected, time to protect, false alarms)."""
    r = r.merge(ticks[["call", "t", "state_now"]], on=["call", "t"])
    out = {}
    # seconds from the start of each distress block to the first non-NORMAL mode inside it
    delays, missed = [], 0
    for call, g in r.groupby("call"):
        for a, b, s in spans[call]:
            if s not in DISTRESS:
                continue
            seg = g[(g.t >= a) & (g.t <= b)]
            prot = seg[seg["mode"] != Mode.NORMAL.value]
            if len(seg) == 0:
                continue
            if len(prot):
                delays.append(float(prot.t.iloc[0] - a))
            else:
                missed += 1
    out["distress_blocks"] = len(delays) + missed
    out["distress_blocks_never_protected"] = missed
    out["median_s_to_protect"] = float(np.median(delays)) if delays else None
    dist_ticks = r[r.state_now.isin(DISTRESS)]
    out["distress_ticks_left_in_normal"] = float((dist_ticks["mode"] == "normal").mean())
    # calm time before the first distress block: how often pressure was relieved without need
    pre = []
    for call, g in r.groupby("call"):
        first = min([a for a, _, s in spans[call] if s in DISTRESS], default=np.inf)
        pre.append(g[(g.t < first) & (g.state_now == "calm")])
    pre = pd.concat(pre)
    out["calm_ticks_before_distress"] = len(pre)
    out["calm_ticks_not_normal"] = float((pre["mode"] != "normal").mean()) if len(pre) else None
    out["handoff_share"] = float((r["mode"] == "handoff").mean())
    return out


def forecast_quality(ticks: pd.DataFrame, spans: dict, calls: dict, params: ForecastParams) -> dict:
    """AUROC, Brier and ECE of each forecaster at 5, 15 and 30 s."""
    makers = {"adaptive_pf": lambda: DualForecaster(params, seed=0),
              "particle_filter": lambda: ParticleForecaster(params, seed=0),
              "persistence": PersistenceForecaster, "ewma": EwmaForecaster}
    res = {}
    for name, mk in makers.items():
        rows = []
        for call, states in calls.items():
            f = mk()
            f.reset()
            for s in states:
                fc = f.update(s, s.t)
                for h in HORIZONS:
                    rows.append({"h": h, "p": getattr(fc, f"p_distress_{h}s"),
                                 "y": future_distress(spans[call], s.t, h), "ready": s.baseline_ready})
        df = pd.DataFrame(rows)
        df = df[df.ready]
        res[name] = {}
        for h in HORIZONS:
            d = df[df.h == h]
            y, p = d.y.astype(int).to_numpy(), d.p.to_numpy()
            bins = np.clip((p * 10).astype(int), 0, 9)
            ece = sum(abs(y[bins == k].mean() - p[bins == k].mean()) * (bins == k).mean()
                      for k in range(10) if (bins == k).any())
            res[name][f"{h}s"] = {"auroc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
                                  "ece": float(ece), "base_rate": float(y.mean()), "n": int(len(y))}
    return res


def emission_check(test: pd.DataFrame, params: ForecastParams, n_sim: int = 20000, seed: int = 0) -> dict:
    """KS and Wasserstein between held-out EMOTE output per true state and the fitted model's predictive."""
    rng = np.random.default_rng(seed)
    d = usable(test, params.min_reliability)
    Y = obs_matrix(d)
    spk = np.array(params.speaker_cov)
    out = {}
    for s in STATES:
        y = Y[(d.state_window == s).to_numpy()]
        cov = np.array(params.emissions[s].cov) + spk
        sim = rng.multivariate_normal(params.emissions[s].mean, cov, size=n_sim)
        out[s] = {"n_ticks": int(len(y))}
        for k, name in enumerate(("logit_distress", "arousal")):
            ks = ks_2samp(y[:, k], sim[:, k])
            out[s][name] = {"ks": float(ks.statistic), "wasserstein": float(wasserstein_distance(y[:, k], sim[:, k])),
                            "sd_real": float(y[:, k].std()), "sd_model": float(sim[:, k].std()),
                            "mean_real": float(y[:, k].mean()), "mean_model": float(sim[:, k].mean())}
    return out


def main(argv: list[str] | None = None) -> None:
    """CLI: with/without comparison and forecast quality -> ``eval/forecast_report.md``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=Path("data/interim/forecast/test.parquet"))
    ap.add_argument("--out", type=Path, default=Path("eval/forecast_report.json"))
    a = ap.parse_args(argv)
    ticks = pd.read_parquet(a.test)
    spans = json.loads(a.test.with_suffix(".spans.json").read_text())
    calls = {c: [EmoteState.model_validate_json(j) for j in g.sort_values("t").emote_state]
             for c, g in ticks.groupby("call")}
    params = load_params()
    base = load_config()
    setups = {
        "off": (lambda: None, base),
        "advisory": (lambda: GuardedForecaster(DualForecaster(params, seed=0)), base),
        "deescalate": (lambda: GuardedForecaster(DualForecaster(params, seed=0)),
                       base.model_copy(update={"forecast_policy": "deescalate_only"})),
        "crashing": (lambda: GuardedForecaster(_Crash()), base),
    }
    lab = ticks[ticks.state_window.notna() & ticks.baseline_ready]
    report = {"n_calls": len(calls), "n_ticks": len(ticks), "setups": {}}
    ref = None
    for name, (mk, cfg) in setups.items():
        r = replay(calls, mk, cfg)
        m = r.merge(lab[["call", "t", "state_window"]], on=["call", "t"])
        y = m.state_window.isin(DISTRESS).astype(int)
        res = {"emote_distress_auroc": float(roc_auc_score(y, m.distress_prob)), **safety_metrics(r, ticks, spans)}
        if ref is None:
            ref = r
        res["decisions_identical_to_off"] = float((r["mode"].to_numpy() == ref["mode"].to_numpy()).mean())
        res["distress_prob_identical_to_off"] = bool(np.array_equal(r.distress_prob.to_numpy(), ref.distress_prob.to_numpy()))
        report["setups"][name] = res
        print(name, json.dumps(res), flush=True)
    report["forecast_quality"] = forecast_quality(ticks, spans, calls, params)
    report["emission_check_heldout"] = emission_check(ticks, params)
    report["params"] = {"source_emissions": params.source_emissions, "source_rates": params.source_rates}
    a.out.write_text(json.dumps(report, indent=2))
    a.out.with_suffix(".md").write_text(render(report))
    print(render(report))


def render(rep: dict) -> str:
    """eval/forecast_report.md from the JSON report."""
    L = ["# Forecaster as a fallback: with/without comparison", "",
         "**Data provenance.** Stitched acted clips (CREMA-D). A stress test of the forecaster and control loop: "
         "the block order is chosen by us, so these calls are not ground truth for real state transitions, and "
         "nothing here is real-world validation. Decision quality is reported separately in "
         "`decision_report.md`.", "",
         f"{rep['n_calls']} held-out stitched calls ({rep['n_ticks']} ticks) from CREMA-D test actors, never used to "
         "train EMOTE or fit the forecaster. EMOTE's recorded output is replayed through the safety controller.", "",
         f"- Observation model: {rep['params']['source_emissions']}.",
         f"- Transition rates: {rep['params']['source_rates']}.", "",
         "## Does the forecaster change detection or protection?", "",
         "| Set-up | EMOTE distress AUROC | distress_prob identical to off | Decisions identical to off | "
         "Distress blocks never protected | Median s to protect | Distress ticks left in normal | "
         "Calm ticks not normal (before first distress) | Handoff share |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep["setups"].items():
        L.append(f"| {k} | {r['emote_distress_auroc']:.3f} | {r['distress_prob_identical_to_off']} | "
                 f"{r['decisions_identical_to_off']:.1%} | {r['distress_blocks_never_protected']}/{r['distress_blocks']} | "
                 f"{r['median_s_to_protect']:.1f} | {r['distress_ticks_left_in_normal']:.1%} | "
                 f"{r['calm_ticks_not_normal']:.1%} | {r['handoff_share']:.1%} |")
    L += ["", "`off` = no forecaster. `advisory` = shipped default (adaptive particle filter + HMM cross-check). `deescalate` = opt-in policy where a high forecast "
          "may also trigger de-escalation. `crashing` = a forecaster that raises every tick, behind the guard.", "",
          "## Forecast quality (secondary)", "",
          "Target: the true state is agitated or subdued distress at any time in the next h seconds. The stitched "
          "calls change state every ~9 s in random order, so this tests the filter, not real call dynamics.", "",
          "| Method | Horizon | AUROC | Brier | ECE | Base rate |", "|---|---|---|---|---|---|"]
    for m, hs in rep["forecast_quality"].items():
        for h, r in hs.items():
            L.append(f"| {m} | {h} | {r['auroc']:.3f} | {r['brier']:.3f} | {r['ece']:.3f} | {r['base_rate']:.2f} |")
    L += ["", "## Held-out check of the fitted observation model", "",
          "Real EMOTE output on test actors per true state vs the model fitted on calibration actors "
          "(KS statistic and Wasserstein distance; lower is closer).", "",
          "| State | Ticks | Output | KS | Wasserstein | Mean real / model | SD real / model |", "|---|---|---|---|---|---|---|"]
    for s, r in rep["emission_check_heldout"].items():
        for k in ("logit_distress", "arousal"):
            x = r[k]
            L.append(f"| {s} | {r['n_ticks']} | {k} | {x['ks']:.3f} | {x['wasserstein']:.3f} | "
                     f"{x['mean_real']:.2f} / {x['mean_model']:.2f} | {x['sd_real']:.2f} / {x['sd_model']:.2f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
