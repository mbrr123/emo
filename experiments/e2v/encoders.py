"""emotion2vec+ (FunASR) encoder wrapper for the accuracy experiment. Not used by the shipped system.

emotion2vec+ base/large: https://huggingface.co/emotion2vec, FunASR Model Open Source License 1.1
(use, modify, share; attribution and model names must be kept). Weights are not in git.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unk")
NEG = (0, 1, 2, 6)  # angry, disgusted, fearful, sad


class E2vEncoder:
    """Utterance-level emotion2vec+ embedding (mean-pooled) and its own 9-way class scores."""

    def __init__(self, size: str = "base", threads: int = 4):
        import logging

        import torch

        torch.set_num_threads(threads)
        logging.getLogger().setLevel(logging.WARNING)
        from funasr import AutoModel

        path = os.environ.get(f"AIR_E2V_{size.upper()}", str(REPO / "models" / f"e2v_{size}"))
        self.model = AutoModel(model=path, disable_update=True, device="cpu", log_level="WARNING")
        self.dim = 768 if size == "base" else 1024

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size < 8000:
            return None
        r = self.model.generate(x, granularity="utterance", extract_embedding=True, disable_pbar=True)[0]
        return np.asarray(r["feats"], np.float32), np.asarray(r["scores"], np.float32)
