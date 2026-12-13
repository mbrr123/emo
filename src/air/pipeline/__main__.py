"""CLI for the end-to-end runner. See ``air.pipeline``."""

from __future__ import annotations

import argparse
import json
import logging

from air.pipeline.run import find_audio, run_batch, run_file, run_mic


def make_agent(a: argparse.Namespace):  # noqa: ANN201 - air.voiceagent.CollectorAgent
    """The collector voice agent, with every fixed line rendered before the mic opens."""
    from air.voiceagent import TTS, CollectorAgent, NullPlayer, load_config

    cfg = load_config()
    if a.speaker is not None:
        dev = int(a.speaker) if a.speaker.isdigit() else a.speaker
        cfg = cfg.model_copy(update={"tts": cfg.tts.model_copy(update={"output_device": dev})})
    tts = TTS(cfg.tts, backend=a.tts)
    agent = CollectorAgent(cfg, tts, player=NullPlayer() if a.sim_borrower and tts.backend == "silent" else None)
    took = agent.prerender()
    print(f"voice agent: TTS {tts.describe()}, {len(agent.script.all_clips())} lines ready in {took:.1f} s", flush=True)
    return agent


def main(argv: list[str] | None = None) -> None:
    """CLI: run recordings, folders or the live microphone through the full pipeline."""
    ap = argparse.ArgumentParser(prog="python -m air.pipeline")
    ap.add_argument("audio", nargs="*", help="recordings or folders (sidecars <name>.turns.csv / .labels.csv)")
    ap.add_argument("--mic", action="store_true", help="live microphone")
    ap.add_argument("--device", default=None, help="input device index or name (mic)")
    ap.add_argument("--seconds", type=float, default=None, help="stop the mic call after this long")
    ap.add_argument("--call-id", default=None)
    ap.add_argument("--out", default="runs", help="output folder for <call>.jsonl / .parquet")
    ap.add_argument("--speed", type=float, default=None,
                    help="pace file replay (1 = real time, wall-clock safety); default: as fast as possible")
    ap.add_argument("--turns", default=None, help="agent turns CSV (start,end s) for a single file")
    ap.add_argument("--labels", default=None, help="labels CSV (start,end,state) for a single file")
    ap.add_argument("--holdoff", type=float, default=None,
                    help="half-duplex hold-off after TTS ends (s); default 0.3, or the voice agent's turns.holdoff_s")
    ap.add_argument("--no-half-duplex", action="store_true", help="files: ignore .turns.csv (A/B the gate)")
    ap.add_argument("--control-port", type=int, default=None, help="mic: UDP port for start/end/stop")
    ap.add_argument("--egemaps-only", action="store_true", help="skip wav2vec2 (fallback backend)")
    ap.add_argument("--no-forecast", action="store_true")
    ap.add_argument("--llm", action="store_true",
                    help="turn on the Qwen3 agents (tool-using HAMILTON agent, handoff brief); async, never on the tick")
    ap.add_argument("--llm-model", default=None, help="override the Ollama model in config/hamilton.yaml (e.g. qwen3:1.7b)")
    ap.add_argument("--supervisor", choices=["llm", "rules", "off"], default=None,
                    help="EMOTE supervisor policy (default: config/emote_supervisor.yaml; llm needs --llm)")
    ap.add_argument("--voice-agent", action="store_true",
                    help="mic: the collector voice agent speaks the script and hands off on HANDOFF (config/voice_agent.yaml)")
    ap.add_argument("--tts", default=None, help="voice agent: override tts.backend (piper | sapi | pyttsx3 | espeak | silent)")
    ap.add_argument("--speaker", default=None, help="voice agent: output device index or name")
    ap.add_argument("--sim-borrower", default=None, metavar="WAV",
                    help="voice agent rehearsal without a person: answer each agent line with the next labelled turn "
                         "of WAV (needs WAV.labels.csv) instead of the mic")
    ap.add_argument("--quiet", action="store_true", help="no per-tick lines")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    kw = {"use_w2v2": not a.egemaps_only, "forecast": not a.no_forecast, "llm": a.llm}
    if a.supervisor:
        from air.emote.supervisor import load_config as load_sup

        kw["supervisor_cfg"] = load_sup(policy=a.supervisor)
    if a.llm_model:
        from air.hamilton import load_config

        hc = load_config()
        kw["hamilton_cfg"] = hc.model_copy(update={"explanation": hc.explanation.model_copy(
            update={"model": a.llm_model})})

    def show(r: dict) -> None:
        if a.quiet:
            return
        d = r.get("distress_prob")
        print(f"t={r['t']:6.1f} {r.get('pred')!s:16s} distress={'  -  ' if d is None else f'{d:.2f}'} "
              f"conf={(r.get('confidence') or 0):.2f} mode={r['mode']:10s} -> {r.get('executed')}"
              f"{'  [muted %.0f%%]' % (100 * r['muted_fraction']) if r.get('muted_fraction') else ''}"
              f"{'  [EMOTE on fallback]' if r.get('sup_fallback') else ''}"
              f"{'  [low-confidence mark]' if r.get('sup_low_conf') else ''}"
              f"  {r['total_ms']:.0f} ms", flush=True)

    if a.voice_agent or a.sim_borrower:
        if not (a.mic or a.sim_borrower):
            ap.error("--voice-agent needs --mic (or --sim-borrower WAV)")
        agent = make_agent(a)
        holdoff = a.holdoff if a.holdoff is not None else agent.cfg.turns.holdoff_s
        if a.sim_borrower:
            from air.voiceagent.sim import SimBorrower, load_turns

            turns = load_turns(a.sim_borrower)
            kw["source_factory"] = lambda ring: SimBorrower(ring, agent, turns)
        dev = int(a.device) if a.device and a.device.isdigit() else a.device
        s = run_mic(a.call_id or "live", a.out, a.seconds, device=dev, holdoff_s=holdoff,
                    control_port=a.control_port, on_record=show, voice_agent=agent, **kw)
        print(json.dumps(s, indent=1, default=str))
        return
    if a.holdoff is None:
        a.holdoff = 0.3
    if a.mic:
        dev = int(a.device) if a.device and a.device.isdigit() else a.device
        s = run_mic(a.call_id or "live", a.out, a.seconds, device=dev, holdoff_s=a.holdoff,
                    control_port=a.control_port, on_record=show, **kw)
        print(json.dumps(s, indent=1, default=str))
        return
    files = find_audio(a.audio)
    if not files:
        ap.error("give recordings/folders, or --mic")
    if len(files) == 1:
        s = run_file(files[0], a.call_id, a.out, speed=a.speed, turns=a.turns, labels=a.labels,
                     on_record=show, holdoff_s=a.holdoff, half_duplex=not a.no_half_duplex, **kw)
        print(json.dumps(s, indent=1, default=str))
        return
    if a.call_id or a.turns or a.labels:
        ap.error("--call-id/--turns/--labels apply to a single file; use sidecar files for folders")
    for s in run_batch(files, a.out, speed=a.speed, on_record=None if a.quiet else show,
                       holdoff_s=a.holdoff, half_duplex=not a.no_half_duplex, **kw):
        print(json.dumps({k: v for k, v in s.items() if k != "records"}, default=str))


if __name__ == "__main__":
    main()
