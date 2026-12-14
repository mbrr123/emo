"""Full call view: EMOTE, the distress forecast, the safety gate and HAMILTON side by side.

Pure drawing helpers (no Streamlit state) so they can be unit tested on recorded ticks. ``live.py``
lays them out. Everything here reads the flat per-tick records written by ``air.pipeline``
(see ``air.pipeline.records``); nothing recomputes a decision.
"""

from __future__ import annotations

import html
import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

STATE_COLOR = {"calm": "#2e9e5b", "agitated": "#d9480f", "subdued_distress": "#6741d9", "uncertain": "#868e96"}
STATE_LABEL = {"calm": "Calm", "agitated": "Agitated", "subdued_distress": "Subdued distress",
               "uncertain": "Uncertain / listening"}
MODE_COLOR = {"normal": "#2e9e5b", "deescalate": "#f08c00", "handoff": "#c92a2a"}
MODE_LABEL = {"normal": "Normal", "deescalate": "De-escalate", "handoff": "Handoff"}
ACTIONS = ["continue", "slow_down_empathise", "offer_restructuring", "human_handoff"]
ACTION_COLOR = {"continue": "#2e9e5b", "slow_down_empathise": "#1c7ed6", "offer_restructuring": "#0c8599",
                "human_handoff": "#c92a2a"}
ACTION_LABEL = {"continue": "Continue", "slow_down_empathise": "Slow down & empathise",
                "offer_restructuring": "Offer restructuring", "human_handoff": "Human handoff"}
RULE_LABEL = {
    "1_failsafe": "Rule 1 · fail-safe (audio or pipeline unreliable)",
    "2_distress": "Rule 2 · distress detected",
    "3_low_confidence": "Rule 3 · low confidence",
    "4_rising_risk": "Rule 4 · distress forecast rising",
    "5_normal": "Rule 5 · no risk indicators",
    "hysteresis_hold": "Holding the stricter mode (exit dwell)",
    "handoff_latched": "Handoff latched for the rest of the call",
}
CSS = """<style>
.card {border-radius: 14px; padding: 12px 16px; color: white; margin-bottom: 6px;}
.card h2 {margin: 0; font-size: 1.9rem; line-height: 1.15; color: white; padding: 0;}
.card .lbl {margin: 0; font-size: 0.85rem; opacity: 0.9; text-transform: uppercase; letter-spacing: .04em;}
.card .sub {margin: 4px 0 0 0; font-size: 0.95rem; opacity: 0.95;}
.chips span {display: inline-block; border-radius: 10px; padding: 1px 8px; margin: 2px 3px 2px 0;
             font-size: 0.82rem; border: 1px solid #ced4da;}
.chips .on {background: #e7f5ff; border-color: #74c0fc; color: #1864ab;}
.chips .off {color: #adb5bd; text-decoration: line-through;}
.expl {font-size: 0.95rem; color: #343a40; margin: 4px 0;}
.line {font-size: 0.95rem; color: #1864ab; font-style: italic; margin: 4px 0;}
.trace {height: 300px; overflow-y: auto; border: 1px solid #e9ecef; border-radius: 10px; padding: 6px 8px;
        font-size: 0.82rem; background: #fcfcfd; display: flex; flex-direction: column-reverse;}
.trace .ev {margin: 2px 0; line-height: 1.3;}
.trace .who {display: inline-block; border-radius: 8px; padding: 0 6px; color: white; font-size: 0.75rem;
             margin-right: 4px;}
.trace .t {color: #868e96; font-variant-numeric: tabular-nums; margin-right: 4px;}
.trace .tool {font-family: ui-monospace, monospace; font-size: 0.76rem; color: #495057;}
.agent {border: 1px solid #d0bfff; border-radius: 12px; padding: 8px 12px; background: #f8f0fc; margin: 4px 0;}
.agent .hd {font-size: 0.8rem; text-transform: uppercase; letter-spacing: .04em; color: #862e9c;}
.brief {border: 2px solid #c92a2a; border-radius: 12px; padding: 8px 12px; background: #fff5f5; margin: 4px 0;
        font-size: 0.92rem;}
.brief .hd {font-size: 0.8rem; text-transform: uppercase; letter-spacing: .04em; color: #c92a2a;}
.mock {font-size: 0.72rem; color: #862e9c; border: 1px dashed #be4bdb; border-radius: 6px; padding: 0 4px;}
</style>"""


def _e(s: object) -> str:
    return html.escape("" if s is None else str(s))


def _fmt(v: float | None, f: str = "{:.2f}") -> str:
    return "–" if v is None else f.format(v)


def card(label: str, title: str, color: str, sub: str = "", dim: bool = False) -> str:
    """HTML for one coloured status card."""
    return (f"<div class='card' style='background:{color};opacity:{0.6 if dim else 1}'>"
            f"<p class='lbl'>{_e(label)}</p><h2>{_e(title)}</h2>"
            + (f"<p class='sub'>{sub}</p>" if sub else "") + "</div>")


# ------------------------------------------------------------------------------- panels
def emote_card(r: dict | None) -> str:
    """Card with EMOTE's current state, distress and confidence."""
    r = r or {}
    pred = r.get("pred") or "uncertain"
    sub = (f"distress <b>{_fmt(r.get('distress_prob'))}</b> · confidence <b>{_fmt(r.get('confidence'))}</b>"
           f"<br>arousal {_fmt(r.get('arousal'), '{:+.2f}')} · valence {_fmt(r.get('valence'), '{:+.2f}')}")
    provisional = bool(r) and not r.get("baseline_ready")
    if provisional:
        sub += "<br>provisional: baseline still learning"
    flags = [txt for key, txt in (("sup_fallback", "eGeMAPS fallback (supervisor)"),
                                  ("sup_low_conf", "marked low-confidence (supervisor)")) if r.get(key)]
    if flags:
        sub += "<br>" + " · ".join(flags)
    return card("EMOTE · caller state", STATE_LABEL.get(pred, pred), STATE_COLOR.get(pred, "#868e96"), sub,
                dim=provisional)


def forecast_bands(r: dict | None) -> dict:
    """Uncertainty bands and regime probabilities, parsed from the tick's EmoteState JSON when present."""
    try:
        fc = json.loads((r or {}).get("emote_state") or "{}").get("forecast") or {}
    except (TypeError, ValueError):
        fc = {}
    return {"bands": {h: fc.get(f"band_{h}s") for h in (5, 15, 30)}, "regimes": fc.get("regime_probs") or {},
            "method": fc.get("method"), "cross_check": fc.get("cross_check") or {},
            "escalation_per_min": fc.get("escalation_per_min"), "escalation_band": fc.get("escalation_band_per_min"),
            "prior_escalation_per_min": fc.get("prior_escalation_per_min"),
            "recovery_per_min": fc.get("recovery_per_min"), "s_to_distress_median": fc.get("s_to_distress_median")}


def forecast_fig(r: dict | None) -> go.Figure:
    """Distress now and the advisory forecast at 5, 15 and 30 s."""
    r = r or {}
    hs = [0, 5, 15, 30]
    ps = [r.get("distress_prob"), r.get("p_distress_5s"), r.get("p_distress_15s"), r.get("p_distress_30s")]
    fig = go.Figure()
    extra = forecast_bands(r)
    lo = [r.get("distress_prob")] + [(extra["bands"][h] or [None, None])[0] for h in (5, 15, 30)]
    hi = [r.get("distress_prob")] + [(extra["bands"][h] or [None, None])[1] for h in (5, 15, 30)]
    if all(v is not None for v in lo + hi):
        fig.add_trace(go.Scatter(x=hs + hs[::-1], y=hi + lo[::-1], fill="toself", fillcolor="rgba(201,42,42,0.12)",
                                 line={"width": 0}, hoverinfo="skip", showlegend=False))
    if all(v is not None for v in ps):
        fig.add_trace(go.Scatter(x=hs, y=ps, mode="lines+markers+text", line={"color": "#c92a2a", "width": 3},
                                 text=[f"{100 * p:.0f}%" for p in ps], textposition="top center",
                                 cliponaxis=False, hoverinfo="skip", showlegend=False))
    cc = extra["cross_check"]
    hmm = [cc.get("hmm_p_distress_now"), cc.get("hmm_p_distress_5s"), cc.get("hmm_p_distress_15s"),
           cc.get("hmm_p_distress_30s")]
    if all(v is not None for v in hmm):
        fig.add_trace(go.Scatter(x=hs, y=hmm, mode="lines+markers", name="HMM cross-check",
                                 line={"color": "#868e96", "width": 1.5, "dash": "dash"}, marker={"size": 5},
                                 hovertemplate="HMM forward filter: %{y:.0%}<extra></extra>", showlegend=False))
    fig.add_hline(y=0.5, line={"color": "#fa5252", "width": 1, "dash": "dot"})
    title = "Distress forecast (advisory)"
    if extra["method"] == "adaptive_pf":
        title = "Distress forecast · adaptive Monte Carlo"
    fig.update_layout(height=200, margin={"l": 35, "r": 15, "t": 30, "b": 25},
                      title={"text": title, "font": {"size": 14}},
                      xaxis={"tickvals": hs, "ticktext": ["now", "+5 s", "+15 s", "+30 s"], "range": [-2, 32]},
                      yaxis={"range": [0, 1.08], "tickformat": ".0%"})
    return fig


def regime_text(r: dict | None) -> str:
    """One line describing the forecaster's regime probabilities."""
    reg = forecast_bands(r)["regimes"]
    if not reg:
        return ""
    top = max(reg, key=reg.get)
    out = f"most likely trajectory: <b>{_e(top)}</b> ({100 * reg[top]:.0f}%)"
    return out + (f"<br>{caller_speed_text(r)}" if caller_speed_text(r) else "")


def caller_speed_text(r: dict | None) -> str:
    """What the adaptive filter has learned about this caller's escalation speed, vs the population prior."""
    fb = forecast_bands(r)
    esc, prior = fb["escalation_per_min"], fb["prior_escalation_per_min"]
    if esc is None or prior is None or fb["method"] != "adaptive_pf":
        return ""
    ratio = esc / prior if prior > 0 else 1.0
    word = "faster than" if ratio > 1.3 else "slower than" if ratio < 0.77 else "about as fast as"
    band = fb["escalation_band"]
    txt = (f"this caller escalates <b>{esc:.1f}/min</b>"
           + (f" ({band[0]:.1f} to {band[1]:.1f})" if band else "") + f", {word} a typical caller ({prior:.1f}/min)")
    if fb["s_to_distress_median"] is not None:
        txt += f" · median time to next distress ~{fb['s_to_distress_median']:.0f} s"
    return txt


def gate_card(r: dict | None, watchdog: dict | None = None) -> str:
    """Safety controller: mode, the rule that fired, why, and which HAMILTON actions it allows."""
    src = watchdog or r or {}
    mode = src.get("mode") or "normal"
    rule = src.get("rule") or ""
    sub = _e(RULE_LABEL.get(rule, rule))
    if src.get("latched"):
        sub += " · <b>latched</b>"
    if watchdog:
        sub = "<b>Watchdog:</b> pipeline stalled, controller acted without EMOTE<br>" + sub
    return card("Safety controller · gate", MODE_LABEL.get(mode, mode), MODE_COLOR.get(mode, "#868e96"), sub)


def allowed_chips(r: dict | None) -> str:
    """Chips showing which actions the safety mask allows."""
    allowed = set(((r or {}).get("allowed") or "").split(",")) - {""}
    chips = "".join(f"<span class='{'on' if a in allowed else 'off'}'>{_e(ACTION_LABEL[a])}</span>" for a in ACTIONS)
    return f"<div class='chips'>allowed: {chips}</div>"


def triggers_text(r: dict | None) -> str:
    """Which safety rules fired on this tick, as readable text."""
    try:
        trig = json.loads((r or {}).get("triggers") or "{}")
    except (TypeError, ValueError):
        trig = {}
    parts = []
    for k, v in sorted(trig.items()):
        parts.append(f"{_e(k)} {v:.2f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{_e(k)} {_e(v)}")
    reason = (r or {}).get("reason")
    return (f"<div class='expl'>{_e(reason)}</div>" if reason else "") + \
        (f"<div class='kv'>inputs: {' · '.join(parts)}</div>" if parts else "")


def hamilton_card(r: dict | None) -> str:
    """Card with the executed action (and the proposal, if the mask overrode it)."""
    r = r or {}
    ex = r.get("executed") or "continue"
    prop = r.get("proposed")
    step = r.get("script_step")
    sub = f"script step: {_e(step)}" if step else ""
    if prop and prop != ex:
        sub += (" · " if sub else "") + f"proposed {_e(ACTION_LABEL.get(prop, prop))}, safety gate overrode"
    if r.get("proposal_source") == "agent":
        sub += (" · " if sub else "") + "chosen by the Qwen3 agent, validated and enforced"
    elif r.get("proposal_source") == "ranker" and r.get("agent_status") not in (None, "disabled"):
        sub += (" · " if sub else "") + "chosen by the ranker"
    return card("HAMILTON · recommended action", ACTION_LABEL.get(ex, ex), ACTION_COLOR.get(ex, "#495057"), sub)


def hamilton_text(r: dict | None) -> str:
    """HAMILTON's explanation and suggested line for the human agent."""
    r = r or {}
    out = ""
    if r.get("explanation"):
        src = r.get("explanation_source")
        out += f"<div class='expl'>{_e(r['explanation'])}" + (f" <span class='kv'>({_e(src)})</span>" if src else "") + "</div>"
    if r.get("suggested_line"):
        out += f"<div class='line'>Suggested line: “{_e(r['suggested_line'])}”</div>"
    return out


def scores_fig(r: dict | None) -> go.Figure:
    """Bar chart of HAMILTON's per-action scores; disallowed actions greyed out."""
    r = r or {}
    acts = [a for a in ACTIONS if r.get(f"score_{a}") is not None]
    allowed = set((r.get("allowed") or "").split(","))
    vals = [r[f"score_{a}"] for a in acts]
    colors = [ACTION_COLOR[a] if a in allowed else "#dee2e6" for a in acts]
    fig = go.Figure(go.Bar(x=vals, y=[ACTION_LABEL[a] for a in acts], orientation="h", marker_color=colors,
                           text=[f"{v:+.2f}" for v in vals], textposition="outside", cliponaxis=False, width=0.6))
    lo = min([0.0] + vals) - 0.3
    hi = max([0.0] + vals) + 0.6
    fig.update_layout(height=40 + 30 * max(1, len(acts)), margin={"l": 10, "r": 25, "t": 26, "b": 5},
                      title={"text": "Ranker scores (grey = blocked by the gate)", "font": {"size": 13}},
                      xaxis={"range": [lo, hi], "visible": False}, yaxis={"autorange": "reversed"})
    return fig


# ------------------------------------------------------------------------------- timeline
def segments(rows: list[dict], key: str) -> list[tuple[float, float, str]]:
    """Run-length segments (start, end, value) of a categorical column; each tick covers (t-1, t]."""
    out: list[list] = []
    for r in rows:
        v = r.get(key)
        if v is None:
            continue
        t0, t1 = r["t"] - 1.0, r["t"]
        if out and out[-1][2] == v and abs(out[-1][1] - t0) < 1e-6:
            out[-1][1] = t1
        else:
            out.append([t0, t1, v])
    return [tuple(s) for s in out]


LANES = [("pred", "EMOTE state", STATE_COLOR, STATE_LABEL), ("mode", "Safety gate", MODE_COLOR, MODE_LABEL),
         ("executed", "HAMILTON", ACTION_COLOR, ACTION_LABEL)]


def call_timeline(ticks: list[dict], window_s: float | None = None, show_forecast: bool = True,
                  watchdog_ts: list[float] | None = None) -> go.Figure:
    """Whole-call timeline: distress and forecast on top, state, mode and action lanes below."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.04)
    if not ticks:
        return fig.update_layout(height=380)
    t_end = ticks[-1]["t"]
    t0 = 0.0 if window_s is None else max(0.0, t_end - window_s)
    rows = [r for r in ticks if r["t"] >= t0]
    t = [r["t"] for r in rows]
    fig.add_trace(go.Scatter(x=t, y=[r.get("distress_prob") for r in rows], name="distress prob",
                             line={"color": "#c92a2a", "width": 3}), row=1, col=1)
    if any(r.get("distress_raw") is not None for r in rows):
        fig.add_trace(go.Scatter(x=t, y=[r.get("distress_raw") for r in rows], name="distress, instant",
                                 mode="markers", marker={"color": "#ff8787", "size": 5}), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=[r.get("p_distress_15s") for r in rows], name="forecast +15 s",
                             line={"color": "#e64980", "width": 1.5, "dash": "dash"}), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=[r.get("confidence") for r in rows], name="confidence",
                             line={"color": "#868e96", "dash": "dot"}), row=1, col=1)
    if show_forecast and rows[-1].get("p_distress_30s") is not None:
        last = rows[-1]
        fig.add_trace(go.Scatter(x=[t_end, t_end + 5, t_end + 15, t_end + 30],
                                 y=[last.get("distress_prob"), last.get("p_distress_5s"), last.get("p_distress_15s"),
                                    last.get("p_distress_30s")],
                                 name="forecast now", mode="lines+markers",
                                 line={"color": "#c92a2a", "dash": "dash"}), row=1, col=1)
    fig.add_hline(y=0.5, line={"color": "#fa5252", "width": 1, "dash": "dot"}, row=1, col=1)
    # speech activity strip at the bottom of the top panel
    for s0, s1, v in segments(rows, "is_speech"):
        if v:
            fig.add_shape(type="rect", x0=s0, x1=s1, y0=-0.06, y1=-0.02, line_width=0, fillcolor="#adb5bd",
                          row=1, col=1)
    ready = next((r["t"] for r in ticks if r.get("baseline_ready")), None)
    if ready is not None and ready >= t0:
        fig.add_vline(x=ready, line={"color": "#2e9e5b", "dash": "dot"}, row=1, col=1)
        fig.add_annotation(x=ready, y=1.0, text="baseline ready", showarrow=False, xanchor="left",
                           font={"size": 11, "color": "#2e9e5b"}, row=1, col=1)
    # categorical lanes
    for i, (key, _name, colors, labels) in enumerate(LANES):
        y0, y1 = 2 - i - 0.4, 2 - i + 0.4
        for s0, s1, v in segments(rows, key):
            fig.add_shape(type="rect", x0=s0, x1=s1, y0=y0, y1=y1, line_width=0,
                          fillcolor=colors.get(v, "#868e96"), row=2, col=1)
            if s1 - s0 >= 8:
                fig.add_annotation(x=(s0 + s1) / 2, y=2 - i, text=labels.get(v, v), showarrow=False,
                                   font={"color": "white", "size": 11}, row=2, col=1)
    for w in watchdog_ts or []:
        if w is not None and w >= t0:
            fig.add_vline(x=w, line={"color": "#000", "width": 2}, row=2, col=1)
    x_hi = t_end + (31 if show_forecast else 1)
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 10, "b": 30},
                      legend={"orientation": "h", "y": 1.06, "x": 0})
    fig.update_yaxes(range=[-0.08, 1.05], tickformat=".0%", row=1, col=1)
    fig.update_yaxes(range=[-0.5, 2.5], tickvals=[2, 1, 0], ticktext=[n for _, n, _, _ in LANES], row=2, col=1,
                     showgrid=False)
    fig.update_xaxes(range=[t0, x_hi], row=1, col=1)
    fig.update_xaxes(range=[t0, x_hi], title_text="call time (s)", row=2, col=1)
    return fig


CAUSE_LABEL = {
    "acoustic": ("Your voice vs your own baseline", "#d9480f"),
    "model_distress": ("EMOTE model: distress score", "#c92a2a"),
    "forecast": ("Forecast: distress expected soon", "#e64980"),
    "low_confidence": ("EMOTE unsure for too long", "#868e96"),
    "fault": ("Audio or pipeline fault", "#212529"),
    "startup": ("Waiting for the first reading", "#868e96"),
    "operator": ("Operator pressed handoff", "#212529"),
    "none": ("No risk indicators", "#2e9e5b"),
}
NOW_GAUGES = (("loudness", "loudness z"), ("speech_rate", "rate z"), ("f0", "pitch z"))


def _bar(v: float | None, lo: float, hi: float, color: str, mark: float | None = None) -> str:
    """Tiny horizontal bar (0..1 or a z-score range) with an optional threshold tick."""
    if v is None:
        return "<div style='height:10px;background:#f1f3f5;border-radius:5px'></div>"
    w = max(0.0, min(1.0, (v - lo) / (hi - lo))) * 100
    tick = ""
    if mark is not None:
        m = max(0.0, min(1.0, (mark - lo) / (hi - lo))) * 100
        tick = f"<div style='position:absolute;left:{m:.0f}%;top:-3px;width:2px;height:16px;background:#212529'></div>"
    return (f"<div style='position:relative;height:10px;background:#f1f3f5;border-radius:5px'>"
            f"<div style='width:{w:.0f}%;height:10px;background:{color};border-radius:5px'></div>{tick}</div>")


def gauge_svg(value: float | None, title: str, state: str | None, de: float, ho: float, note: str = "") -> str:
    """Semicircle distress gauge as inline SVG (renders with the rest of the page each tick, no chart
    animation lag), coloured by the controller's bands, with the emotion type under it."""
    v = max(0.0, min(1.0, value or 0.0))
    col = "#c92a2a" if v >= ho else "#f08c00" if v >= de else "#2e9e5b"
    arc = "M 10 60 A 50 50 0 0 1 110 60"

    def seg(a: float, b: float, c: str, w: int) -> str:
        return (f"<path d='{arc}' pathLength='100' fill='none' stroke='{c}' stroke-width='{w}' "
                f"stroke-dasharray='0 {100 * a:.1f} {100 * (b - a):.1f} 200'/>")
    bands = seg(0, de, "#d3f9d8", 14) + seg(de, ho, "#ffe8cc", 14) + seg(ho, 1, "#ffe3e3", 14)
    bar = seg(0, v, col, 8) if v > 0 else ""
    num = "–" if value is None else f"{100 * v:.0f}%"
    lab = STATE_LABEL.get(state, state) if state else "no reading yet"
    return (f"<div style='text-align:center'><div style='font-size:0.95rem;color:#495057'>{_e(title)}</div>"
            f"<svg viewBox='0 0 120 70' style='width:100%;max-width:260px'>{bands}{bar}"
            f"<text x='60' y='58' text-anchor='middle' font-size='18' font-weight='600' fill='{col}'>{num}</text></svg>"
            f"<div><span style='background:{STATE_COLOR.get(state, '#868e96')};color:white;border-radius:10px;"
            f"padding:2px 12px;font-weight:600'>{_e(lab)}</span></div>"
            + (f"<div class='kv' style='opacity:.75'>{_e(note)}</div>" if note else "") + "</div>")


def now_html(r: dict | None, agitation_z: float = 2.0, deescalate_at: float = 0.4) -> str:
    """'Right now' readout: this second's unsmoothed EMOTE estimate next to the smoothed one the safety
    rules read, and loudness / speech rate / pitch relative to the caller's own baseline."""
    r = r or {}
    raw, sm = r.get("distress_raw"), r.get("distress_prob")
    st_raw = r.get("state_raw")
    if raw is None:
        head = "<i>no new estimate this second (silence, agent speaking or too little speech)</i>"
    else:
        head = (f"this second: <b style='color:{STATE_COLOR.get(st_raw, '#495057')}'>"
                f"{_e(STATE_LABEL.get(st_raw, st_raw))}</b>")
    rows = [f"<div class='kv' style='margin-bottom:4px'><b>Right now</b> · {head}</div>",
            "<table style='width:100%;font-size:0.8rem;border-collapse:collapse;line-height:1.1'>",
            f"<tr><td style='width:34%;white-space:nowrap'>this second</td><td style='width:14%'><b>{_fmt(raw)}</b></td>"
            f"<td>{_bar(raw, 0, 1, '#ff8787', deescalate_at)}</td></tr>",
            f"<tr><td style='white-space:nowrap'>Overall</td><td><b>{_fmt(sm)}</b></td><td>{_bar(sm, 0, 1, '#c92a2a', deescalate_at)}</td></tr>"]
    ready = bool(r.get("baseline_ready"))
    for key, name in NOW_GAUGES:
        z = r.get(f"{key}__z")
        hot = ready and z is not None and z >= agitation_z
        col = "#d9480f" if hot else "#74c0fc"
        rows.append(f"<tr><td style='white-space:nowrap'>{name}</td><td><b style='color:{'#d9480f' if hot else 'inherit'}'>"
                    f"{_fmt(z, '{:+.1f}') if ready else '–'}</b></td>"
                    f"<td>{_bar(z if ready else None, -3, 6, col, agitation_z)}</td></tr>")
    rows.append("</table>")
    be = r.get("backend")
    if be:
        rows.append(f"<div class='kv'>model this second: <b>{'wav2vec2 (full)' if be == 'w2v2' else 'eGeMAPS (light)'}</b>"
                    + (" · CPU busy, light model" if r.get("emote_light") else "") + "</div>")
    note = (f"z = vs this caller's own baseline. Tick = de-escalate level ({deescalate_at:.1f} distress, "
            f"+{agitation_z:.0f} z on 2 of 3 gauges). "
            + ("" if ready else "z appears once the baseline is learned (~30-60 s of speech)."))
    rows.append(f"<div class='kv' style='opacity:.75'>{note}</div>")
    return "".join(rows)


def why_html(r: dict | None) -> str:
    """Why the safety controller is in its current mode: the cause that started it, for how long, and
    (while holding) what keeps it from relaxing."""
    r = r or {}
    kind = r.get("mode_cause") or "none"
    label, color = CAUSE_LABEL.get(kind, (kind, "#495057"))
    mode = r.get("mode") or "normal"
    since = r.get("mode_since_s")
    started = r.get("mode_cause_reason") or ""
    out = (f"<div style='border-left:5px solid {color};padding:4px 10px;margin:4px 0;background:#f8f9fa'>"
           f"<div class='kv'><b>Why {_e(MODE_LABEL.get(mode, mode)).lower()}?</b> "
           f"<span style='color:{color};font-weight:600'>{_e(label)}</span>"
           + (f" · for {since:.0f} s" if isinstance(since, (int, float)) and mode != "normal" else "") + "</div>")
    if started and mode != "normal":
        out += f"<div class='kv'>{_e(started)}</div>"
    if r.get("rule") == "hysteresis_hold" and r.get("reason"):
        out += f"<div class='kv' style='opacity:.8'>{_e(r.get('reason').split(').', 1)[-1].strip())}</div>"
    return out + "</div>"


def legend_html() -> str:
    """Colour legend for the timeline lanes."""
    def sw(c: str, label: str) -> str:
        return (f"<span style='display:inline-block;width:11px;height:11px;border-radius:2px;background:{c};"
                f"margin:0 4px 0 10px;vertical-align:middle'></span>{_e(label)}")

    short = {"uncertain": "Uncertain"}
    parts = ["<b>State</b>" + "".join(sw(STATE_COLOR[k], short.get(k, v)) for k, v in STATE_LABEL.items()),
             "<b>Gate</b>" + "".join(sw(MODE_COLOR[k], v) for k, v in MODE_LABEL.items()),
             "<b>Action</b>" + "".join(sw(ACTION_COLOR[k], v) for k, v in ACTION_LABEL.items())]
    return "<div class='kv'>" + " &nbsp;&nbsp; ".join(parts) + "</div>"


def call_summary(ticks: list[dict]) -> dict:
    """Seconds spent in each gate mode and each executed action, first handoff time, peak distress."""
    out: dict = {"duration_s": ticks[-1]["t"] if ticks else 0.0, "mode_s": {}, "action_s": {}}
    for r in ticks:
        for key, bucket in (("mode", "mode_s"), ("executed", "action_s")):
            v = r.get(key)
            if v is not None:
                out[bucket][v] = out[bucket].get(v, 0) + 1
    out["first_handoff_t"] = next((r["t"] for r in ticks if r.get("mode") == "handoff"), None)
    ds = [r.get("distress_prob") for r in ticks if r.get("distress_prob") is not None]
    out["peak_distress"] = max(ds) if ds else None
    return out


# ------------------------------------------------------------------------------- LLM agents
WHO_COLOR = {"EMOTE": "#6741d9", "Safety gate": "#c92a2a", "HAMILTON": "#1c7ed6", "HAMILTON validator": "#1971c2",
             "HAMILTON agent": "#862e9c", "Briefing agent": "#a61e4d", "Qwen3": "#5f3dc4", "Assistant": "#2b8a3e",
             "Human agent": "#e8590c", "EMOTE supervisor": "#0b7285", "EMOTE supervisor validator": "#1098ad"}


def trace_events(records: list[dict]) -> list[dict]:
    """All agent-trace messages in the records, in order (each record carries the ones since the last)."""
    out: list[dict] = []
    for r in records:
        raw = r.get("agent_events")
        if not raw:
            continue
        try:
            evs = json.loads(raw) if isinstance(raw, str) else list(raw)
        except (TypeError, ValueError):
            continue
        # show when the message reached the pipeline (the record's call time); agent messages also carry
        # the call time of the snapshot they reason about (``t``), shown as "re" when it differs
        out += [{**e, "at": r.get("t") if r.get("t") is not None else e.get("t")} for e in evs if isinstance(e, dict)]
    return out


def _who(name: str) -> str:
    base = "tool" if name.startswith("tool:") else name
    color = "#495057" if base == "tool" else WHO_COLOR.get(name, "#495057")
    return f"<span class='who' style='background:{color}'>{_e(name)}</span>"


def trace_html(events: list[dict], n: int = 40) -> str:
    """Scrollable message log: EMOTE -> HAMILTON -> safety gate -> LLM agents -> tools, newest at the bottom."""
    if not events:
        return ("<div class='trace'><div class='ev kv'>No agent messages yet. They appear when the caller's "
                "state, the safety mode or the script step changes.</div></div>")
    rows = []
    for e in events[-n:]:
        # no raw newlines: a blank line would end Streamlit's HTML block and print the rest as text
        text = _e(e.get("text")).replace("\n", "<br>")
        if e.get("kind") in ("tool_call", "tool_result"):
            text = f"<span class='tool'>{text}</span>"
        at, t = float(e.get("at") or e.get("t") or 0), float(e.get("t") or 0)
        re_ = f" <span class='t'>(re {t:.0f}s)</span>" if abs(at - t) >= 2 else ""
        rows.append(f"<div class='ev'><span class='t'>{at:4.0f}s</span>{_who(str(e.get('src')))}"
                    f"&rarr; {_who(str(e.get('dst')))} {text}{re_}</div>")
    # column-reverse keeps the view pinned to the newest message
    return "<div class='trace'>" + "".join(reversed(rows)) + "</div>"


AGENT_STATUS_TEXT = {
    "idle": "waiting for a trigger (state, mode or script-step change)",
    "thinking": "Qwen3 is calling tools and deciding…",
    "proposed": "proposal ready",
    "timeout": "timed out: ranker and template in charge",
    "error": "LLM unavailable: ranker and template in charge",
    "rejected": "reply rejected by the checks: ranker and template in charge",
    "cancelled": "stopped early (mode changed or handed off)",
    "disabled": "LLM off (start with the Qwen3 agents box ticked)",
}


def agent_html(r: dict | None) -> str:
    """The HAMILTON agent's status and latest proposal, with the validator's verdict."""
    r = r or {}
    st = r.get("agent_status")
    if st is None:
        return ("<div class='agent'><div class='hd'>HAMILTON agent · Qwen3</div>"
                "<div class='kv'>LLM agents off for this run (ranker and templates only).</div></div>")
    out = f"<div class='agent'><div class='hd'>HAMILTON agent · Qwen3 (local)</div><div class='kv'>{_e(AGENT_STATUS_TEXT.get(st, st))}"
    if st in ("timeout", "error", "rejected") and r.get("agent_status_detail"):
        out += f" ({_e(r['agent_status_detail'])})"
    if r.get("agent_latency_ms"):
        out += f" · last run {float(r['agent_latency_ms']) / 1000:.1f} s"
    out += "</div>"
    if r.get("agent_action"):
        a = r["agent_action"]
        used = r.get("proposal_source") == "agent"
        out += (f"<div><b>Proposed at {float(r.get('agent_requested_t') or 0):.0f} s:</b> "
                f"<span style='color:{ACTION_COLOR.get(a, '#495057')}'><b>{_e(ACTION_LABEL.get(a, a))}</b></span>"
                f" · {'<b>in use</b>' if used else 'not in use'}: {_e(r.get('agent_verdict'))}</div>")
        if r.get("agent_offer"):
            out += (f"<div>Offer: {_e(r['agent_offer'])} <span class='mock'>MOCK policy</span>"
                    f" <span class='kv'>({_e(r.get('agent_offer_plan'))})</span></div>")
        if r.get("agent_line"):
            out += f"<div class='line'>“{_e(r['agent_line'])}”</div>"
        if r.get("agent_rationale"):
            out += f"<div class='kv'>Why: {_e(r['agent_rationale'])}</div>"
        if r.get("agent_tools"):
            out += f"<div class='kv'>Tools used: {_e(r['agent_tools'].replace(',', ', '))}</div>"
    return out + "</div>"


def brief_html(r: dict | None) -> str:
    """Handoff brief for the human agent (only once the call has handed off)."""
    r = r or {}
    text = r.get("handoff_brief")
    if not text:
        return ""
    src = {"llm": "written by Qwen3", "pending": "template; Qwen3 is writing", "template": "template"}.get(
        str(r.get("brief_status")), f"template ({r.get('brief_status')})")
    lines = "".join(f"<div>{_e(ln)}</div>" for ln in str(text).splitlines())
    return f"<div class='brief'><div class='hd'>Handoff brief for the human agent · {_e(src)}</div>{lines}</div>"


# ------------------------------------------------------------------------------- collector voice agent
VOICE_CSS = """<style>
.convo {height: 230px; overflow-y: auto; border: 1px solid #e9ecef; border-radius: 10px; padding: 6px 10px;
        background: #fcfcfd; display: flex; flex-direction: column-reverse; font-size: 0.93rem;}
.convo .say {margin: 4px 0; padding: 4px 8px; border-radius: 10px; background: #e7f5ff; max-width: 92%;}
.convo .say.gentle, .convo .say.llm {background: #fff4e6;}
.convo .say.offer {background: #e3fafc;}
.convo .say.handoff {background: #ffe3e3; font-weight: 600;}
.convo .bor {margin: 3px 0 3px auto; padding: 2px 8px; border-radius: 10px; background: #f1f3f5; color: #495057;
             font-size: 0.82rem; text-align: right;}
.convo .t {color: #868e96; font-size: 0.75rem; margin-right: 4px; font-variant-numeric: tabular-nums;}
.convo .tag {font-size: 0.72rem; color: #495057; border: 1px solid #ced4da; border-radius: 6px; padding: 0 4px;
             margin-left: 4px;}
.xfer {border-radius: 14px; padding: 14px 18px; color: white; background: #c92a2a; margin-bottom: 6px;
       animation: pulse 1.2s ease-in-out 3;}
.xfer h2 {margin: 0; color: white; font-size: 1.7rem; padding: 0;}
@keyframes pulse {0% {opacity: 1;} 50% {opacity: .55;} 100% {opacity: 1;}}
</style>"""

LINE_KIND_LABEL = {"script": "script", "gentle": "empathise", "llm": "Qwen3 line", "offer": "hardship request noted",
                   "handoff": "handoff", "reprompt": "re-prompt"}
VOICE_STATUS = {"speaking": ("Agent speaking · mic muted", "#1c7ed6"),
                "listening": ("Listening to the borrower", "#2e9e5b"),
                "handed_off": ("Transferred to a human colleague", "#c92a2a"),
                "ended": ("Call closed by the agent", "#495057"),
                "error": ("Voice agent stopped (error)", "#868e96")}


def voice_rows(records: list[dict]) -> list[dict]:
    """The voice agent's lines and borrower-turn events, in call order."""
    return [r for r in records if r.get("kind") in ("agent_say", "agent_turn")]


def voice_status(records: list[dict]) -> str | None:
    """speaking | listening | handed_off | ended | error, or None if no voice agent ran."""
    rows = voice_rows(records)
    if not rows:
        return None
    status = "listening"
    for r in rows:
        if r.get("kind") == "agent_say":
            status = "speaking"
        elif r.get("event") in ("handed_off", "ended", "error"):
            status = r["event"]
    if status == "speaking":
        last = next(r for r in reversed(rows) if r.get("kind") == "agent_say")
        if (last.get("wall_time") or 0) + float(last.get("dur_s") or 0) + 0.3 < _now():
            status = "listening"
        later = [r for r in rows if r.get("kind") == "agent_turn" and r.get("event") == "agent_line_cut"
                 and (r.get("wall_time") or 0) >= (last.get("wall_time") or 0)]
        if later:
            status = "listening"
    return status


def _now() -> float:
    import time

    return time.time()


def voice_status_html(records: list[dict], step: str | None = None) -> str:
    """Big status card for the voice agent (red transfer banner once it has handed off)."""
    st = voice_status(records)
    if st is None:
        return ""
    if st == "handed_off":
        say = next((r for r in reversed(records) if r.get("kind") == "agent_say" and r.get("line_kind") == "handoff"),
                   {})
        return (f"<div class='xfer'><p class='lbl' style='margin:0'>COLLECTOR VOICE AGENT</p>"
                f"<h2>Transferred to a human colleague</h2>"
                f"<p class='sub' style='margin:4px 0 0 0'>at {float(say.get('t') or 0):.0f} s · the agent has stopped "
                "talking · brief below</p></div>")
    title, color = VOICE_STATUS.get(st, (st, "#495057"))
    sub = f"script step <b>{_e((step or '').replace('_', ' '))}</b>" if step else ""
    return card("Collector voice agent", title, color, sub)


def conversation_html(records: list[dict], n: int = 30) -> str:
    """The agent's own lines and the borrower's turns (timing and voice state only: no words are heard)."""
    out = []
    for r in voice_rows(records)[-n:]:
        t = f"<span class='t'>{float(r.get('t') or 0):5.0f} s</span>"
        if r.get("kind") == "agent_say":
            k = r.get("line_kind") or "script"
            tag = LINE_KIND_LABEL.get(k, k)
            mode = r.get("mode")
            out.append(f"<div class='say {_e(k)}'>{t}<b>Agent:</b> {_e(r.get('line'))}"
                       f"<span class='tag'>{_e(tag)}</span>"
                       + (f"<span class='tag' style='color:{MODE_COLOR.get(mode, '#495057')}'>{_e(MODE_LABEL.get(mode, mode))}</span>"
                          if mode else "") + "</div>")
        elif r.get("event") == "borrower_turn_end":
            pred = r.get("pred") or "uncertain"
            out.append(f"<div class='bor'>{t}Borrower spoke {float(r.get('speech_s') or 0):.1f} s · "
                       f"<span style='color:{STATE_COLOR.get(pred, '#495057')}'>{_e(STATE_LABEL.get(pred, pred))}</span>"
                       f" · distress {_fmt(r.get('distress_prob'))}</div>")
        elif r.get("event") == "agent_line_cut":
            out.append(f"<div class='bor'>{t}agent stopped its line for the handoff</div>")
    if not out:
        return "<div class='convo'><div class='kv'>Waiting for the agent's first line...</div></div>"
    return "<div class='convo'>" + "".join(reversed(out)) + "</div>"
