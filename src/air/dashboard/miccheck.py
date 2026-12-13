"""Microphone check before a live demo.

    python -m air.dashboard.miccheck --list            # input devices (index, host API, default rate)
    python -m air.dashboard.miccheck                   # 5 s from the default mic: level, clipping, speech share
    python -m air.dashboard.miccheck --device 1 --seconds 8
    python -m air.dashboard.miccheck --record 60 my_voice.wav   # save a backup clip (replay it in the dashboard)

Speak normally while it records. Good: speech peaks between -25 and -3 dBFS, no clipping, and Silero
hears speech in most of the time you were talking. Too quiet (peaks under -35 dBFS) makes every
indicator noisy; raise the input level in Windows Sound settings, or move closer.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

SR = 16_000


def input_devices() -> list[dict]:
    """Input devices with their host API (sounddevice)."""
    import sounddevice as sd

    apis = sd.query_hostapis()
    default_in = sd.default.device[0] if sd.default.device is not None else None
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] < 1:
            continue
        out.append({"index": i, "name": d["name"], "hostapi": apis[d["hostapi"]]["name"],
                    "default_samplerate": int(d["default_samplerate"]), "is_default": i == default_in})
    return out


def record(seconds: float, device: int | str | None = None) -> np.ndarray:
    """Mono float32 at 16 kHz (captures at the device rate if 16 kHz is refused, then resamples)."""
    import sounddevice as sd

    from air.audio.sources import to_mono_16k

    try:
        x = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32", device=device)
        sd.wait()
        return x[:, 0]
    except Exception:
        rate = int(sd.query_devices(device, "input")["default_samplerate"])
        x = sd.rec(int(seconds * rate), samplerate=rate, channels=1, dtype="float32", device=device)
        sd.wait()
        return to_mono_16k(x[:, 0], rate, SR)


def level_report(x: np.ndarray) -> dict:
    """Level, noise floor and clipping statistics for a recording."""
    x = np.asarray(x, dtype=np.float64)
    frame = int(0.032 * SR)
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12) if n else np.array([1e-6])
    db = 20 * np.log10(rms)
    return {
        "peak_dbfs": float(20 * np.log10(np.max(np.abs(x)) + 1e-12)),
        "speech_level_dbfs": float(np.percentile(db, 90)),
        "noise_floor_dbfs": float(np.percentile(db, 10)),
        "clipped_pct": float(100 * np.mean(np.abs(x) >= 0.99)),
    }


def speech_share(x: np.ndarray) -> float | None:
    """Share of 32 ms chunks Silero calls speech (None if Silero cannot load)."""
    try:
        from air.audio.vad import SileroVad

        p = SileroVad(SR).process(x.astype(np.float32))
    except Exception:
        return None
    return float(np.mean(p >= 0.5)) if len(p) else 0.0


def verdict(rep: dict, share: float | None) -> list[str]:
    """Plain-language advice from a level report and the VAD's speech share."""
    msgs = []
    if rep["clipped_pct"] > 0.1:
        msgs.append("CLIPPING: lower the mic input level (Windows Sound > Input > device properties).")
    if rep["peak_dbfs"] < -35:
        msgs.append("TOO QUIET: raise the input level or move closer to the mic.")
    if rep["speech_level_dbfs"] - rep["noise_floor_dbfs"] < 15:
        msgs.append("NOISY: speech is less than 15 dB above the background. Find a quieter spot or a headset.")
    if share is not None and share < 0.3:
        msgs.append("LITTLE SPEECH DETECTED: did you speak for most of the recording? Check the device choice.")
    return msgs or ["OK: level and noise look fine for the demo."]


def main(argv: list[str] | None = None) -> None:
    """CLI: list devices, run a 5 s mic check, or record a test file."""
    ap = argparse.ArgumentParser(prog="python -m air.dashboard.miccheck")
    ap.add_argument("--list", action="store_true", help="list input devices and exit")
    ap.add_argument("--device", default=None, help="input device index or name (default: system default)")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--record", nargs=2, metavar=("SECONDS", "WAV"), help="record a clip to WAV (16 kHz mono)")
    a = ap.parse_args(argv)
    try:
        devs = input_devices()
    except Exception as e:  # PortAudio missing or no audio subsystem
        sys.exit(f"Could not open the audio system: {e}")
    if a.list:
        for d in devs:
            star = "*" if d["is_default"] else " "
            print(f"{star} {d['index']:3d}  {d['hostapi']:22s} {d['default_samplerate']:6d} Hz  {d['name']}")
        print("* = default input. Pass the index with --device (MME or WASAPI entries both work).")
        return
    if not devs:
        sys.exit("No input devices found. Plug in / enable a microphone and check Windows privacy settings "
                 "(Settings > Privacy & security > Microphone > let desktop apps access your microphone).")
    dev = int(a.device) if a.device and str(a.device).isdigit() else a.device
    secs = float(a.record[0]) if a.record else a.seconds
    print(f"Recording {secs:.0f} s from {'default input' if dev is None else dev}. Speak normally now...", flush=True)
    x = record(secs, dev)
    rep = level_report(x)
    share = speech_share(x)
    print(f"peak {rep['peak_dbfs']:.1f} dBFS | speech level {rep['speech_level_dbfs']:.1f} dBFS | "
          f"noise floor {rep['noise_floor_dbfs']:.1f} dBFS | clipped {rep['clipped_pct']:.2f} %"
          + ("" if share is None else f" | speech {100 * share:.0f} % of chunks"))
    for m in verdict(rep, share):
        print(m)
    if a.record:
        import soundfile as sf

        sf.write(a.record[1], x, SR, subtype="PCM_16")
        print(f"saved {a.record[1]}")


if __name__ == "__main__":
    main()
