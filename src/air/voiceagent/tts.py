"""Local text-to-speech for the collector agent, with a disk cache so fixed lines are pre-rendered.

Backends, all offline:

- ``piper``: Piper neural voices (``pip install piper-tts``; voice files from ``python -m air.voiceagent
  fetch``). About 0.3 s to render a 10 s line on a laptop CPU.
- ``sapi``: the Windows built-in voices through PowerShell's System.Speech. Needs nothing installed;
  one PowerShell process renders a whole batch of lines.
- ``pyttsx3``: if installed (SAPI on Windows, espeak on Linux).
- ``espeak``: ``espeak-ng`` / ``espeak`` on Linux (cloud tests).
- ``silent``: silence of the line's estimated length (tests, or a machine with no voice at all).

``auto`` picks the first that works in that order. Every rendered clip is cached as a WAV under
``cache_dir`` keyed by backend, voice, speed and text, so the second start-up renders nothing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from air.voiceagent.config import TTSConfig
from air.voiceagent.script import spoken

log = logging.getLogger(__name__)

Clip = tuple[np.ndarray, int]  # float32 mono samples, sample rate

_SAPI_PS1 = r"""
param([string]$Json, [string]$Voice = "", [switch]$List)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($List) { $s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name + " | " + $_.VoiceInfo.Culture }; exit 0 }
if ($Voice) {
  $m = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -like "*$Voice*" } | Select-Object -First 1
  if ($m) { $s.SelectVoice($m.VoiceInfo.Name) }
}
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$items = Get-Content -Raw -Encoding UTF8 $Json | ConvertFrom-Json
foreach ($it in $items) {
  $s.Rate = [int]$it.rate
  $s.SetOutputToWaveFile($it.path, $fmt)
  $s.Speak([string]$it.text)
  $s.SetOutputToNull()
}
$s.Dispose()
"""


def _read_wav(path: Path) -> Clip:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x, dtype=np.float32), int(sr)


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), x, sr, subtype="PCM_16")
    os.replace(tmp, path)


def estimate_s(text: str) -> float:
    """Rough speaking time: ~2.7 words per second plus a short tail."""
    return 0.4 + len(text.split()) / 2.7


class TTS:
    """Render text to audio with one local backend, through a WAV cache."""

    def __init__(self, cfg: TTSConfig | None = None, backend: str | None = None) -> None:
        self.cfg = cfg or TTSConfig()
        self.cache = self.cfg.path(self.cfg.cache_dir)
        self._piper = None
        self.backend = self._choose(backend or self.cfg.backend)
        log.info("TTS backend: %s", self.describe())

    # ------------------------------------------------------------------ backend choice
    def _piper_ok(self) -> bool:
        if not self.cfg.path(self.cfg.piper_model).exists():
            return False
        try:
            import piper_tts  # noqa: F401
        except ImportError:
            try:
                import piper  # noqa: F401
            except ImportError:
                return False
        return True

    @staticmethod
    def _powershell() -> str | None:
        return shutil.which("powershell") or shutil.which("powershell.exe") or shutil.which("pwsh")

    def _choose(self, want: str) -> str:
        if want != "auto":
            return want
        if self._piper_ok():
            return "piper"
        if os.name == "nt" and self._powershell():
            return "sapi"
        try:
            import pyttsx3  # noqa: F401

            return "pyttsx3"
        except ImportError:
            pass
        if shutil.which("espeak-ng") or shutil.which("espeak"):
            return "espeak"
        return "silent"

    def describe(self) -> str:
        if self.backend == "piper":
            return f"piper ({Path(self.cfg.piper_model).stem})"
        if self.backend in ("sapi", "pyttsx3"):
            return f"{self.backend} ({self.cfg.voice or 'default voice'})"
        return self.backend

    # ------------------------------------------------------------------ cache
    def _speed(self, calm: bool) -> str:
        if self.backend == "piper":
            return f"ls{self.cfg.deescalate_length_scale if calm else self.cfg.piper_length_scale}"
        return f"r{self.cfg.deescalate_rate if calm else self.cfg.rate}"

    def _key(self, text: str, calm: bool) -> Path:
        voice = self.cfg.piper_model if self.backend == "piper" else self.cfg.voice
        h = hashlib.sha1(f"{self.backend}|{voice}|{self._speed(calm)}|{text}".encode()).hexdigest()[:20]
        return self.cache / f"{self.backend}_{h}.wav"

    def cached(self, text: str, calm: bool = False) -> bool:
        return self.backend == "silent" or self._key(text, calm).exists()

    # ------------------------------------------------------------------ render
    def render(self, text: str, calm: bool = False) -> Clip:
        """Audio for ``text`` (from the cache if it is there)."""
        return self.render_many([(text, calm)])[0]

    def render_many(self, items: list[tuple[str, bool]]) -> list[Clip]:
        """Render a batch (cached ones are read back). One PowerShell process for all SAPI lines."""
        if self.backend == "silent":
            return [(np.zeros(int(estimate_s(t) * 16_000), np.float32), 16_000) for t, _ in items]
        todo = [(t, c) for t, c in dict.fromkeys(items) if not self._key(t, c).exists()]
        if todo:
            t0 = time.perf_counter()
            try:
                getattr(self, f"_render_{self.backend}")(todo)
            except Exception:  # noqa: BLE001 - fall back to silence rather than crash the call
                log.exception("TTS %s failed on %d line(s)", self.backend, len(todo))
            log.info("rendered %d line(s) with %s in %.1f s", len(todo), self.backend, time.perf_counter() - t0)
        out = []
        for t, c in items:
            p = self._key(t, c)
            out.append(_read_wav(p) if p.exists() else (np.zeros(int(estimate_s(t) * 16_000), np.float32), 16_000))
        return out

    def _render_piper(self, todo: list[tuple[str, bool]]) -> None:
        if self._piper is None:
            try:
                from piper_tts import PiperVoice, SynthesisConfig
            except ImportError:
                from piper import PiperVoice, SynthesisConfig  # type: ignore[no-redef]
            self._piper = (PiperVoice.load(str(self.cfg.path(self.cfg.piper_model))), SynthesisConfig)
        voice, syn = self._piper
        for text, calm in todo:
            ls = self.cfg.deescalate_length_scale if calm else self.cfg.piper_length_scale
            chunks = list(voice.synthesize(spoken(text, "piper"), syn(length_scale=ls, volume=1.0)))
            if not chunks:
                continue
            x = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
            _write_wav(self._key(text, calm), x, chunks[0].sample_rate)

    def _render_sapi(self, todo: list[tuple[str, bool]]) -> None:
        ps = self._powershell()
        if ps is None:
            raise RuntimeError("PowerShell not found")
        self.cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "sapi.ps1"
            script.write_text(_SAPI_PS1, encoding="utf-8")
            items = [{"text": spoken(t, "sapi"), "rate": self.cfg.deescalate_rate if c else self.cfg.rate,
                      "path": str(self._key(t, c).with_suffix(".sapi.wav"))} for t, c in todo]
            js = Path(d) / "lines.json"
            js.write_text(json.dumps(items), encoding="utf-8")
            cmd = [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Json", str(js)]
            if self.cfg.voice:
                cmd += ["-Voice", self.cfg.voice]
            subprocess.run(cmd, check=True, capture_output=True, timeout=30 + 10 * len(items))
        for (t, c), it in zip(todo, items, strict=True):
            raw = Path(it["path"])
            if raw.exists():
                x, sr = _read_wav(raw)
                _write_wav(self._key(t, c), x, sr)
                raw.unlink()

    def _render_pyttsx3(self, todo: list[tuple[str, bool]]) -> None:
        import pyttsx3

        eng = pyttsx3.init()
        if self.cfg.voice:
            for v in eng.getProperty("voices"):
                if self.cfg.voice.lower() in (v.name or "").lower():
                    eng.setProperty("voice", v.id)
                    break
        base = eng.getProperty("rate") or 180
        raws = []
        for t, c in todo:
            eng.setProperty("rate", int(base * (1 + 0.06 * (self.cfg.deescalate_rate if c else self.cfg.rate))))
            raw = self._key(t, c).with_suffix(".raw.wav")
            raw.parent.mkdir(parents=True, exist_ok=True)
            eng.save_to_file(spoken(t, "pyttsx3"), str(raw))
            raws.append(raw)
        eng.runAndWait()
        for (t, c), raw in zip(todo, raws, strict=True):
            if raw.exists():
                x, sr = _read_wav(raw)
                _write_wav(self._key(t, c), x, sr)
                raw.unlink()

    def _render_espeak(self, todo: list[tuple[str, bool]]) -> None:
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        for t, c in todo:
            raw = self._key(t, c).with_suffix(".raw.wav")
            raw.parent.mkdir(parents=True, exist_ok=True)
            speed = 150 + 10 * (self.cfg.deescalate_rate if c else self.cfg.rate)
            subprocess.run([exe, "-s", str(speed), "-w", str(raw), spoken(t, "espeak")], check=True,
                           capture_output=True, timeout=30)
            x, sr = _read_wav(raw)
            _write_wav(self._key(t, c), x, sr)
            raw.unlink()

    # ------------------------------------------------------------------ helpers
    def list_voices(self) -> list[str]:
        if self.backend == "piper":
            d = self.cfg.path(self.cfg.piper_model).parent
            return sorted(p.stem for p in d.glob("*.onnx"))
        ps = self._powershell()
        if ps is None:
            return []
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "sapi.ps1"
            script.write_text(_SAPI_PS1, encoding="utf-8")
            r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-List"],
                               capture_output=True, text=True, timeout=30)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def join_clips(clips: list[Clip], gap_s: float = 0.25) -> Clip:
    """Concatenate clips (resampled to the first one's rate if they differ) with a short pause."""
    if not clips:
        return np.zeros(0, np.float32), 16_000
    sr = clips[0][1]
    parts = []
    for x, r in clips:
        if r != sr and len(x):
            idx = np.linspace(0, len(x) - 1, int(len(x) * sr / r))
            x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        if parts:
            parts.append(np.zeros(int(gap_s * sr), np.float32))
        parts.append(x)
    return np.concatenate(parts).astype(np.float32), sr


# ---------------------------------------------------------------------------------------------- playback
class Player:
    """Non-blocking playback on the speakers through sounddevice; ``busy`` until the clip has played."""

    def __init__(self, device: int | str | None = None, volume: float = 0.9, tail_s: float = 0.15) -> None:
        self.device = device
        self.volume = volume
        self.tail_s = tail_s
        self._until = 0.0
        self._sd = None
        try:
            import sounddevice as sd

            self._sd = sd
        except Exception:  # noqa: BLE001 - no PortAudio: behave like NullPlayer
            log.warning("sounddevice unavailable: the agent's lines are not played")

    def play(self, clip: Clip) -> float:
        """Start playing; returns the clip length in seconds."""
        x, sr = clip
        dur = len(x) / sr if sr else 0.0
        if self._sd is not None and len(x):
            try:
                self._sd.play(np.clip(x * self.volume, -1, 1).astype(np.float32), sr, device=self.device,
                              blocking=False)
            except Exception:  # noqa: BLE001
                log.exception("playback failed")
        self._until = time.monotonic() + dur + self.tail_s
        return dur

    @property
    def busy(self) -> bool:
        return time.monotonic() < self._until

    def stop(self) -> None:
        if self._sd is not None and self.busy:
            try:
                self._sd.stop()
            except Exception:  # noqa: BLE001
                log.debug("stop failed", exc_info=True)
        self._until = 0.0


class NullPlayer(Player):
    """Plays nothing but keeps the same timing (tests, headless replay)."""

    def __init__(self, *a, **kw) -> None:  # noqa: D107
        self.volume, self.tail_s, self._until, self._sd, self.device = 1.0, 0.0, 0.0, None, None
