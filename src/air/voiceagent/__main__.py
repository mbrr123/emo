"""Voice agent tools.

    python -m air.voiceagent fetch [--voice amy|jenny|lessac]   # Piper voice into models/piper (~63 MB)
    python -m air.voiceagent prerender                          # render every fixed line into the cache
    python -m air.voiceagent say "Hello there" [--calm]         # render and play one line
    python -m air.voiceagent voices                             # voices the chosen backend has
    python -m air.voiceagent script                             # print every line the agent can say
"""

from __future__ import annotations

import argparse
import logging
import time
import urllib.request
from pathlib import Path

from air.voiceagent.config import REPO, load_config

PIPER_VOICES = {
    "amy": "en_US/amy/medium/en_US-amy-medium",
    "jenny": "en_GB/jenny_dioco/medium/en_GB-jenny_dioco-medium",
    "lessac": "en_US/lessac/medium/en_US-lessac-medium",
}
HF = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/"


def fetch(voice: str, dest: Path) -> Path:
    """Download a Piper voice (.onnx + .onnx.json) into ``dest``; skips files already there."""
    rel = PIPER_VOICES[voice]
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / (Path(rel).name + ".onnx")
    for suffix in (".onnx", ".onnx.json"):
        p = dest / (Path(rel).name + suffix)
        if p.exists() and p.stat().st_size > 1000:
            print(f"have {p}")
            continue
        print(f"downloading {HF + rel + suffix}")
        tmp = p.with_suffix(p.suffix + ".part")
        urllib.request.urlretrieve(HF + rel + suffix, tmp)
        tmp.replace(p)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m air.voiceagent")
    ap.add_argument("cmd", choices=["fetch", "prerender", "say", "voices", "script"])
    ap.add_argument("text", nargs="?", default=None)
    ap.add_argument("--voice", default="amy", help="fetch: amy | jenny | lessac")
    ap.add_argument("--tts", default=None, help="override tts.backend (piper | sapi | pyttsx3 | espeak | silent)")
    ap.add_argument("--calm", action="store_true", help="say: render at the de-escalation speed")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if a.cmd == "fetch":
        out = fetch(a.voice, REPO / "models" / "piper")
        print(f"Piper voice ready: {out}")
        cfg = load_config()
        if Path(cfg.tts.piper_model).name != out.name:
            print(f"Set tts.piper_model in config/voice_agent.yaml to models/piper/{out.name} to use it.")
        return

    from air.voiceagent.script import Script
    from air.voiceagent.tts import TTS, Player, join_clips

    cfg = load_config()
    if a.cmd == "script":
        for text, calm in Script(cfg).all_clips():
            print(("[calm] " if calm else "       ") + text)
        return
    tts = TTS(cfg.tts, backend=a.tts)
    print(f"TTS: {tts.describe()}")
    if a.cmd == "voices":
        print("\n".join(tts.list_voices()) or "(none found)")
    elif a.cmd == "prerender":
        clips = Script(cfg).all_clips()
        t0 = time.perf_counter()
        out = tts.render_many(clips)
        total = sum(len(x) / sr for x, sr in out)
        print(f"{len(clips)} clips ({total:.0f} s of speech) ready in {time.perf_counter() - t0:.1f} s; cache {tts.cache}")
    elif a.cmd == "say":
        text = a.text or f"Hello, this is {cfg.agent_name} calling from {cfg.lender}."
        t0 = time.perf_counter()
        clip = join_clips([tts.render(text, a.calm)])
        print(f"rendered in {time.perf_counter() - t0:.2f} s, {len(clip[0]) / clip[1]:.1f} s of audio")
        p = Player(cfg.tts.output_device, cfg.tts.volume)
        p.play(clip)
        while p.busy:
            time.sleep(0.05)


if __name__ == "__main__":
    main()
