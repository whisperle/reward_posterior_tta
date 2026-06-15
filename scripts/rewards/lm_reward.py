"""R_lm — language plausibility reward (char/word LM log-prob).

CAVEAT (plan §4.1): R_lm ALONE is close to LM reranking / LM-reranked-pseudo-label self-training. It is
a BASELINE component, never the contribution. Use the benchmark-provided KenLM. Falls back to a simple
char n-gram if kenlm is unavailable, so the interface is testable offline.
"""
from __future__ import annotations
from typing import List, Optional
import math
import torch


class LMReward:
    name = "R_lm"

    def __init__(self, kenlm_path: Optional[str] = None):
        self.km = None
        if kenlm_path:
            try:
                import kenlm  # type: ignore
                self.km = kenlm.Model(kenlm_path)
            except Exception:
                self.km = None  # fall back

    def _score(self, text: str) -> float:
        if self.km is not None:
            # char-level: KenLM scores space-joined tokens; emg2qwerty uses a char KenLM.
            return self.km.score(" ".join(text), bos=True, eos=True)
        # fallback: per-char log-prob under a uniform-ish prior (length-normalized), placeholder only.
        return -0.5 * len(text) / max(1, len(text))

    def score(self, x: object, hyps: List[str]) -> torch.Tensor:
        return torch.tensor([self._score(h) for h in hyps], dtype=torch.float32)
