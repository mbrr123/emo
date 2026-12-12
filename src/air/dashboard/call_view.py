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
    return card("EMOTE · caller state", STATE_LABEL.get(pred, pred), STATE_COLOR.get(pred, "#868e96"), sub,
                dim=provisional)


def forecast_bands(r: dict | None) -> dict:
    """Uncertainty bands and regime probabilities, parsed from the tick's EmoteState JSON when present."""
    try:
        fc = json.loads((r or {}).get("emote_state") or "{}").get("forecast") or {}
    except (TypeError, ValueError):
        fc = {}
    return {"bands": {h: fc.get(f"band_{h}s") for h in (5, 15, 30)}, "regimes": fc.get("regime_probs") or {},
            "method": fc.get("method")}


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
    fig.add_hline(y=0.5, line={"color": "#fa5252", "width": 1, "dash": "dot"})
    fig.update_layout(height=200, margin={"l": 35, "r": 15, "t": 30, "b": 25},
                      title={"text": "Distress forecast (advisory)", "font": {"size": 14}},
                      xaxis={"tickvals": hs, "ticktext": ["now", "+5 s", "+15 s", "+30 s"], "range": [-2, 32]},
                      yaxis={"range": [0, 1.08], "tickformat": ".0%"})
    return fig


def regime_text(r: dict | None) -> str:
    """One line describing the forecaster's regime probabilities."""
    reg = forecast_bands(r)["regimes"]
    if not reg:
        return ""
    top = max(reg, key=reg.get)
    return f"most likely trajectory: <b>{_e(top)}</b> ({100 * reg[top]:.0f}%)"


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
        sub += (" · " if sub else "") + f"ranker preferred {_e(ACTION_LABEL.get(prop, prop))}, safety gate overrode"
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
