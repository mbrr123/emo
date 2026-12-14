"""Pretrained dimensional speech-emotion encoder (audEERING wav2vec2-large-robust-12-ft-emotion-msp-dim).

We run audEERING's own ONNX export (Zenodo doi:10.5281/zenodo.6221127, CC BY-NC-SA 4.0, research use
only). It is the same network as the Hugging Face checkpoint and needs only ``onnxruntime``, no torch.
Output: arousal, dominance, valence on roughly 0..1, rescaled here to -1..1, plus the 1024-d mean-
pooled last hidden state used as the embedding for our own heads.

The model file is not in git. ``python -m air.emote.fetch`` downloads it to ``models/w2v2-msp-dim/``;
``AIR_W2V2_ONNX`` overrides the path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DEFAULT_ONNX = REPO / "models" / "w2v2-msp-dim" / "model.onnx"
SAMPLE_RATE = 16_000
MIN_SAMPLES = int(0.5 * SAMPLE_RATE)


@dataclass(frozen=True)
class EncoderOutput:
    """Pretrained wav2vec2 outputs for one window: dimensional A/D/V and the pooled embedding."""
    arousal: float  # -1..1
    dominance: float
    valence: float
    embedding: np.ndarray  # (1024,)


def onnx_path() -> Path:
    """Path of the wav2vec2 ONNX file (``AIR_W2V2_ONNX`` overrides the default)."""
    return Path(os.environ.get("AIR_W2V2_ONNX", DEFAULT_ONNX))


def available() -> bool:
    """True if onnxruntime is installed and the ONNX model file exists."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return onnx_path().exists()


def _to_pm1(x: float) -> float:
    return float(np.clip(2.0 * x - 1.0, -1.0, 1.0))


class W2v2Encoder:
    """audEERING wav2vec2 MSP-dim emotion model run through onnxruntime (no torch)."""
    def __init__(self, path: str | Path | None = None, threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.path = Path(path or onnx_path())
        self.session = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
        self._input = self.session.get_inputs()[0].name

    def __call__(self, audio: np.ndarray) -> EncoderOutput | None:
        """16 kHz mono float audio. Returns None if shorter than 0.5 s."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size < MIN_SAMPLES:
            return None
        x = (x - x.mean()) / (x.std() + 1e-7)  # what the HF processor's do_normalize does
        hidden, logits = self.session.run(None, {self._input: x[None, :]})
        a, d, v = (float(t) for t in logits[0])
        return EncoderOutput(_to_pm1(a), _to_pm1(d), _to_pm1(v), hidden[0].astype(np.float32))
