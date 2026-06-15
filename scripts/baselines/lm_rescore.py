"""LM rescoring (no weight update) — decode-time floor the reward-posterior must beat.
Rerank the cached N-best by  ctc_logprob + alpha * lm_logprob (+ beta * word_count). Pick argmax.
"""
from __future__ import annotations
from typing import Dict, List
def rescore(hypotheses: List[Dict], alpha: float = 0.5, beta: float = 0.5) -> str:
    def s(h): return h["ctc_logprob"] + alpha * h.get("lm_logprob", 0.0) + beta * len(h["text"].split())
    return max(hypotheses, key=s)["text"] if hypotheses else ""
