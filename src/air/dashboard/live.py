"""EMOTE live screen: what the detector hears from one voice, second by second.

    python -m air.dashboard            # opens http://localhost:8501
    streamlit run src/air/dashboard/live.py

Starts ``python -m air.pipeline --mic`` (or a real-time replay of a WAV) in a child process and draws
its per-tick records: public state, arousal / valence, distress probability, confidence, the five
detailed estimates, the six acoustic indicators against the caller's own baseline, and audio quality.
The safety controller and HAMILTON still run inside the pipeline (they cost nothing); their output is
hidden unless "Show controller" is ticked.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from air.dashboard.live_proc import LiveRun

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "runs" / "live"
AUDIO_DIRS = [REPO / "demo_audio", REPO / "runs" / "uploads"]

STATE_COLOR = {"calm": "#2e9e5b", "agitated": "#d9480f", "subdued_distress": "#6741d9", "uncertain": "#868e96"}
STATE_LABEL = {"calm": "Calm", "agitated": "Agitated", "subdued_distress": "Subdued distress",
               "uncertain": "Uncertain / listening"}
DETAIL = ["calm", "stressed", "angry", "distressed", "resigned"]
DETAIL_COLOR = {"calm": "#2e9e5b", "stressed": "#f08c00", "angry": "#d9480f", "distressed": "#7048e8",
                "resigned": "#4c6ef5"}
GAUGES = [("f0", "Pitch (F0)", "Hz", "{:.0f}"), ("loudness", "Loudness", "", "{:.2f}"),
          ("speech_rate", "Speech rate", "syll/s", "{:.1f}"), ("jitter", "Jitter", "%", "{:.2f}"),
          ("shimmer", "Shimmer", "dB", "{:.2f}"), ("hnr", "Voice clarity (HNR)", "dB", "{:.1f}")]
WINDOW_S = 90  # seconds shown in the timeline

st.set_page_config(page_title="EMOTE live", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2.6rem; padding-bottom: 0.5rem;}
.tile {border-radius: 14px; padding: 14px 18px; color: white;}
.tile h1 {margin: 0; font-size: 2.6rem; line-height: 1.1; color: white;}
.tile p {margin: 2px 0 0 0; font-size: 1.0rem; opacity: 0.92;}
.kv {font-size: 0.95rem; color: #495057;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------- controls
@st.cache_data(ttl=30)
def _devices() -> list[dict]:
    try:
        from air.dashboard.miccheck import input_devices

        return input_devices()
    except Exception:
        return []


def _wavs() -> list[Path]:
    out: list[Path] = []
    for d in AUDIO_DIRS:
        if d.exists():
            out += sorted(p for p in d.rglob("*.wav"))
    return out


def _run() -> LiveRun | None:
    return st.session_state.get("run")


with st.sidebar:
    st.header("EMOTE live")
    source = st.radio("Input", ["Microphone", "Replay a recording"], horizontal=True)
    device = None
    wav = None
    if source == "Microphone":
        devs = _devices()
        if devs:
            labels = [f"{d['index']}: {d['name']} ({d['hostapi']})" for d in devs]
            default = next((i for i, d in enumerate(devs) if d["is_default"]), 0)
            pick = st.selectbox("Microphone", labels, index=default)
            device = devs[labels.index(pick)]["index"]
        else:
            st.warning("No input devices found. Using the system default.")
    else:
        up = st.file_uploader("WAV file", type=["wav"])
        if up is not None:
            dest = REPO / "runs" / "uploads" / up.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(up.getbuffer())
        files = _wavs()
        if files:
            wav = st.selectbox("Recording", files, format_func=lambda p: p.name,
                               index=len(files) - 1 if up is not None else 0)
        else:
            st.info("Put WAV files in demo_audio/ or upload one.")
    fast = st.checkbox("Light model (eGeMAPS only)", value=False,
                       help="Skips wav2vec2. Use if the laptop cannot keep up (tick time above ~800 ms).")
    show_forecast = st.checkbox("Show distress forecast (advisory, 5/15/30 s)", value=False)
    show_ctrl = st.checkbox("Show controller (safety mode, HAMILTON)", value=False)

    run = _run()
    c1, c2 = st.columns(2)
    if c1.button("Start", type="primary", disabled=bool(run and run.alive), width="stretch"):
        if source == "Replay a recording" and wav is None:
            st.error("Pick a recording first.")
        else:
            call_id = datetime.now().strftime("live-%Y%m%d-%H%M%S")
            st.session_state.run = LiveRun.start(call_id, RUNS, cwd=REPO, mic=source == "Microphone",
                                                 device=device, wav=wav, egemaps_only=fast)
            st.rerun()
    if c2.button("Stop", disabled=not (run and run.alive), width="stretch"):
        run.stop()
        st.rerun()

    with st.expander("Mic check (3 s)"):
        if st.button("Record and measure", disabled=bool(run and run.alive)):
            from air.dashboard.miccheck import level_report, record, verdict

            with st.spinner("Recording: speak normally..."):
                x = record(3.0, device)
            rep = level_report(x)
            st.write(f"Peak {rep['peak_dbfs']:.1f} dBFS, speech {rep['speech_level_dbfs']:.1f} dBFS, "
                     f"noise {rep['noise_floor_dbfs']:.1f} dBFS, clipped {rep['clipped_pct']:.2f} %")
            for m in verdict(rep, None):
                st.write(m)
    st.caption("Talk calmly for about 30 s first: EMOTE compares you against your own baseline, "
               "which it learns at the start of the call.")


# ------------------------------------------------------------------------------- drawing
def _fmt(v, f="{:.2f}"):
    return "–" if v is None else f.format(v)


def tile(r: dict | None) -> None:
    pred = (r or {}).get("pred") or "uncertain"
    conf = (r or {}).get("confidence")
    det = (r or {}).get("detail_top")
    sub = f"confidence {_fmt(conf)}" + (f" · closest detail: {det}" if det else "")
    provisional = r is not None and not r.get("baseline_ready")
    if provisional:
        sub += " · provisional until the baseline is ready"
    st.markdown(f"<div class='tile' style='background:{STATE_COLOR.get(pred, '#868e96')};"
                f"opacity:{0.6 if provisional else 1}'>"
                f"<p>Current state</p><h1>{STATE_LABEL.get(pred, pred)}</h1><p>{sub}</p></div>",
                unsafe_allow_html=True)


def distress_gauge(r: dict | None) -> go.Figure:
    v = (r or {}).get("distress_prob") or 0.0
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * v, number={"suffix": " %", "font": {"size": 40}},
        title={"text": "Distress probability", "font": {"size": 15}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#c92a2a" if v >= 0.5 else "#495057"},
               "steps": [{"range": [0, 30], "color": "#ebfbee"}, {"range": [30, 60], "color": "#fff9db"},
                         {"range": [60, 100], "color": "#fff5f5"}]}))
    fig.update_layout(height=210, margin={"l": 35, "r": 35, "t": 40, "b": 0})
    return fig


def av_plane(ticks: list[dict]) -> go.Figure:
    pts = [r for r in ticks[-20:] if r.get("arousal") is not None and r.get("backend") not in (None, "none")]
    fig = go.Figure()
    for x, y, txt in [(0.5, 0.5, "excited"), (-0.5, 0.5, "agitated"), (-0.5, -0.5, "subdued"), (0.5, -0.5, "calm")]:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, font={"color": "#adb5bd", "size": 13})
    if pts:
        n = len(pts)
        fig.add_trace(go.Scatter(x=[p["valence"] for p in pts], y=[p["arousal"] for p in pts], mode="lines+markers",
                                 line={"color": "#adb5bd", "width": 1},
                                 marker={"size": [4 + 10 * (i + 1) / n for i in range(n)],
                                             "color": [STATE_COLOR.get(p.get("pred"), "#868e96") for p in pts],
                                             "opacity": [0.25 + 0.75 * (i + 1) / n for i in range(n)]},
                                 hoverinfo="skip"))
    fig.update_layout(height=260, margin={"l": 40, "r": 10, "t": 30, "b": 35}, showlegend=False,
                      title={"text": "Arousal × valence (last 20 s)", "font": {"size": 14}},
                      xaxis={"range": [-1, 1], "title": "valence", "zeroline": True, "zerolinecolor": "#dee2e6"},
                      yaxis={"range": [-1, 1], "title": "arousal", "zeroline": True, "zerolinecolor": "#dee2e6"})
    return fig


def timeline(ticks: list[dict], show_forecast: bool) -> go.Figure:
    if not ticks:
        return go.Figure().update_layout(height=280)
    t_end = ticks[-1]["t"]
    rows = [r for r in ticks if r["t"] >= t_end - WINDOW_S]
    t = [r["t"] for r in rows]
    fig = go.Figure()
    # state band along the bottom
    for r in rows:
        fig.add_shape(type="rect", x0=r["t"] - 1, x1=r["t"], y0=-1.0, y1=-0.9, line_width=0, layer="below",
                      fillcolor=STATE_COLOR.get(r.get("pred") or "uncertain", "#868e96"))
        if r.get("is_speech"):
            fig.add_shape(type="rect", x0=r["t"] - 1, x1=r["t"], y0=-0.88, y1=-0.84, line_width=0,
                          fillcolor="#ced4da", layer="below")
    fig.add_trace(go.Scatter(x=t, y=[r.get("distress_prob") for r in rows], name="distress prob",
                             line={"color": "#c92a2a", "width": 3}))
    fig.add_trace(go.Scatter(x=t, y=[r.get("arousal") for r in rows], name="arousal", line={"color": "#f08c00"}))
    fig.add_trace(go.Scatter(x=t, y=[r.get("valence") for r in rows], name="valence", line={"color": "#1c7ed6"}))
    fig.add_trace(go.Scatter(x=t, y=[r.get("confidence") for r in rows], name="confidence",
                             line={"color": "#868e96", "dash": "dot"}))
    if show_forecast and rows[-1].get("p_distress_30s") is not None:
        last = rows[-1]
        fig.add_trace(go.Scatter(x=[t_end, t_end + 5, t_end + 15, t_end + 30],
                                 y=[last.get("distress_prob"), last.get("p_distress_5s"), last.get("p_distress_15s"),
                                    last.get("p_distress_30s")],
                                 name="forecast", mode="lines+markers", line={"color": "#c92a2a", "dash": "dash"}))
    ready = next((r["t"] for r in ticks if r.get("baseline_ready")), None)
    if ready is not None and ready >= t_end - WINDOW_S:
        fig.add_vline(x=ready, line={"color": "#2e9e5b", "dash": "dot"}, annotation_text="baseline ready",
                      annotation_position="top left")
    fig.add_hline(y=0.5, line={"color": "#fa5252", "width": 1, "dash": "dot"})
    fig.update_layout(height=300, margin={"l": 40, "r": 10, "t": 10, "b": 30}, legend={"orientation": "h", "y": 1.08},
                      yaxis={"range": [-1.02, 1.02]},
                      xaxis={"range": [max(0, t_end - WINDOW_S), t_end + (31 if show_forecast else 1)],
                                 "title": "call time (s)"})
    return fig


def bars(names: list[str], vals: list[float], colors: list[str], title: str, labels=None) -> go.Figure:
    fig = go.Figure(go.Bar(x=vals, y=labels or names, orientation="h", marker_color=colors,
                           text=[f"{100 * v:.0f}%" for v in vals], textposition="outside"))
    fig.update_layout(height=200, margin={"l": 10, "r": 30, "t": 30, "b": 10}, title={"text": title, "font": {"size": 14}},
                      xaxis={"range": [0, 1.15], "visible": False}, yaxis={"autorange": "reversed"})
    return fig


def indicators(r: dict | None) -> go.Figure:
    r = r or {}
    names, zs, texts, colors = [], [], [], []
    for key, label, unit, fmt in GAUGES:
        v, z = r.get(key), r.get(f"{key}__z")
        if key == "jitter" and v is not None:
            v = 100 * v
        names.append(label)
        zs.append(0.0 if z is None or not r.get("baseline_ready") else max(-6, min(6, z)))
        texts.append(("–" if v is None else fmt.format(v) + (f" {unit}" if unit else ""))
                     + ("" if z is None or not r.get("baseline_ready") else f"  (z {z:+.1f})"))
        colors.append("#fa5252" if abs(zs[-1]) >= 2 else "#74c0fc")
    fig = go.Figure(go.Bar(x=zs, y=names, orientation="h", marker_color=colors, text=texts,
                           textposition="outside", cliponaxis=False))
    for x in (-2, 2):
        fig.add_vline(x=x, line={"color": "#ced4da", "dash": "dot"})
    fig.update_layout(height=270, margin={"l": 10, "r": 10, "t": 30, "b": 25}, xaxis={"range": [-6, 6], "title": "z vs your baseline"},
                      yaxis={"autorange": "reversed"},
                      title={"text": "Six acoustic indicators (value, and distance from your own baseline)",
                                 "font": {"size": 14}})
    return fig


def status_line(run: LiveRun, ticks: list[dict]) -> None:
    last = ticks[-1] if ticks else None
    if not run.alive and not ticks:
        st.error("The pipeline stopped before its first tick. Log:")
        st.code(run.log_tail(), language="text")
        return
    if last is None:
        st.info(f"Loading models and opening the {'microphone' if run.control_port else 'recording'}... "
                f"({time.time() - run.started_wall:.0f} s; first start takes 10-30 s)")
        return
    speech_s = sum(1 for r in ticks if r.get("is_speech"))
    ready = bool(last.get("baseline_ready"))
    lag = time.time() - (last.get("wall_time") or time.time())
    cols = st.columns([3, 2, 2, 2, 2])
    if ready:
        cols[0].success("Baseline ready: readings are relative to this speaker")
    else:
        cols[0].warning(f"Learning your baseline: keep talking calmly ({speech_s} s of speech heard; "
                        "usually ready after 20-35 s)")
    cols[1].metric("Call time", f"{last['t']:.0f} s")
    cols[2].metric("Speech now", "yes" if last.get("is_speech") else "no")
    snr = last.get("snr_db")
    cols[3].metric("Audio reliability", _fmt(last.get("audio_reliability")),
                   help=None if snr is None else f"SNR {snr:.0f} dB")
    cols[4].metric("Tick time", f"{(last.get('total_ms') or 0):.0f} ms", help=f"display lag {lag:.1f} s")
    if not run.alive:
        st.caption(f"Stopped (exit code {run.returncode}). Records: {run.jsonl}")


@st.fragment(run_every=1.0)
def live_view() -> None:
    run = _run()
    if run is None:
        st.info("Pick the input on the left and press Start.")
        return
    run.poll()
    ticks = run.ticks()
    status_line(run, ticks)
    if not ticks:
        return
    last = ticks[-1]
    a, b, c = st.columns([1.2, 1.0, 1.1])
    with a:
        tile(last)
        st.markdown(f"<div class='kv'>arousal <b>{_fmt(last.get('arousal'), '{:+.2f}')}</b> · "
                    f"valence <b>{_fmt(last.get('valence'), '{:+.2f}')}</b> · "
                    f"dominance <b>{_fmt(last.get('dominance'), '{:+.2f}')}</b> · "
                    f"backend <b>{last.get('backend') or '–'}</b></div>", unsafe_allow_html=True)
        if show_forecast and last.get("p_distress_30s") is not None:
            st.markdown(f"<div class='kv'>forecast P(distress) in 5 s <b>{_fmt(last.get('p_distress_5s'))}</b>"
                        f" · 15 s <b>{_fmt(last.get('p_distress_15s'))}</b>"
                        f" · 30 s <b>{_fmt(last.get('p_distress_30s'))}</b></div>", unsafe_allow_html=True)
        if show_ctrl:
            st.markdown(f"<div class='kv'>safety mode <b>{last.get('mode')}</b> ({last.get('rule')}) · "
                        f"HAMILTON <b>{last.get('executed')}</b></div>", unsafe_allow_html=True)
    with b:
        st.plotly_chart(distress_gauge(last), width="stretch", key="gauge")
    with c:
        st.plotly_chart(av_plane(ticks), width="stretch", key="av")
    st.plotly_chart(timeline(ticks, show_forecast), width="stretch", key="timeline")
    d, e, f = st.columns([1, 1, 1.6])
    pub = ["calm", "agitated", "subdued_distress", "uncertain"]
    with d:
        st.plotly_chart(bars(pub, [last.get(f"p_{s}") or 0.0 for s in pub], [STATE_COLOR[s] for s in pub],
                             "Public state", [STATE_LABEL[s] for s in pub]), width="stretch", key="pub")
    with e:
        st.plotly_chart(bars(DETAIL, [last.get(f"detail_{s}") or 0.0 for s in DETAIL],
                             [DETAIL_COLOR[s] for s in DETAIL], "Detailed estimate (internal)"),
                        width="stretch", key="det")
    with f:
        st.plotly_chart(indicators(last), width="stretch", key="ind")


live_view()
