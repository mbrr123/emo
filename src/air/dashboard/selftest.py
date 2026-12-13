"""Check that a laptop can run the live demo: ``python -m air.dashboard.selftest``.

Loads everything the live pipeline loads (openSMILE, Silero VAD, the wav2vec2 ONNX encoder, the EMOTE
bundles), fails loudly on a scikit-learn version mismatch with the bundles, times the encoder on 3 s
of audio (the per-second cost that decides whether the laptop keeps up), runs 12 s of audio through
the real pipeline, and lists the microphones.
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np


def _ok(msg: str) -> None:
    print(f"  OK    {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"  WARN  {msg}", flush=True)


def main() -> int:
    """Check imports and models, time wav2vec2 and run 12 s of audio through the pipeline."""
    fails = 0
    print(f"Python {sys.version.split()[0]}")
    try:
        import opensmile  # noqa: F401

        _ok("openSMILE")
    except Exception as e:
        print(f"  FAIL  openSMILE: {e}")
        fails += 1
    try:
        from air.audio.vad import SileroVad

        SileroVad()
        _ok("Silero VAD")
    except Exception as e:
        _warn(f"Silero VAD did not load ({e}); the front end will fall back to the energy VAD")

    from air.emote import encoder
    from air.emote.model import MODELS_DIR, EmoteTracker

    for name in ("emote_w2v2.joblib", "emote_egemaps.joblib"):
        if not (MODELS_DIR / name).exists():
            print(f"  FAIL  missing {MODELS_DIR / name}")
            fails += 1
    if not encoder.available():
        print(f"  FAIL  wav2vec2 ONNX not found at {encoder.onnx_path()} (run: python -m air.emote.fetch model)")
        fails += 1
    if fails:
        return 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # sklearn's InconsistentVersionWarning becomes an error here
        try:
            EmoteTracker.load(use_w2v2=True)
            _ok(f"EMOTE bundles load ({MODELS_DIR})")
        except Exception as e:
            print(f"  FAIL  EMOTE bundles: {e}")
            return 1

    enc = encoder.W2v2Encoder()
    x = (0.05 * np.random.default_rng(0).standard_normal(3 * 16_000)).astype(np.float32)
    enc(x)
    ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        enc(x)
        ms.append(1000 * (time.perf_counter() - t0))
    med = float(np.median(ms))
    (_ok if med < 600 else _warn)(f"wav2vec2 on 3 s of audio: {med:.0f} ms median"
                                  + ("" if med < 600 else " (slow: tick in the dashboard 'Light model' if it lags)"))

    from air.pipeline import run_file

    t = np.arange(12 * 16_000) / 16_000
    tone = (0.1 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)).astype(np.float32)
    t0 = time.perf_counter()
    s = run_file(tone, "selftest", out_dir=None)
    _ok(f"pipeline: {s['ticks']} ticks in {time.perf_counter() - t0:.1f} s (tick p95 {s['tick_ms_p95']:.0f} ms)")

    try:
        from air.dashboard.miccheck import input_devices

        devs = input_devices()
        if devs:
            d = next((d for d in devs if d["is_default"]), devs[0])
            _ok(f"{len(devs)} input devices; default: {d['index']}: {d['name']} ({d['hostapi']})")
        else:
            _warn("no input devices found (check Windows microphone privacy settings)")
    except Exception as e:
        _warn(f"audio devices: {e}")
    print("Self-test passed." if not fails else "Self-test FAILED.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
