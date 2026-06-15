"""Reward interface + per-batch normalization + composite combination.

Each reward returns a per-hypothesis score vector R[N] for one input x and its N-best `hyps`.
Rewards are z-normalized PER ADAPTATION BATCH before combination so no component dominates by scale
(plan §3.2). Composite: R = alpha*R_lm + beta*R_sc + gamma*R_bio.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Protocol
import torch


class Reward(Protocol):
    name: str
    def score(self, x: object, hyps: List[str]) -> torch.Tensor: ...  # -> [N]


def znorm(r: torch.Tensor) -> torch.Tensor:
    return (r - r.mean()) / (r.std() + 1e-6)


@dataclass
class CompositeReward:
    components: Dict[str, "Reward"]          # e.g. {"R_lm": ..., "R_sc": ..., "R_bio": ...}
    weights: Dict[str, float]                # {"R_lm": alpha, "R_sc": beta, "R_bio": gamma}
    normalize: bool = True

    def score(self, x: object, hyps: List[str], return_parts: bool = False):
        parts: Dict[str, torch.Tensor] = {}
        total = torch.zeros(len(hyps))
        for k, comp in self.components.items():
            r = comp.score(x, hyps)
            if self.normalize:
                r = znorm(r)
            parts[k] = r
            total = total + self.weights.get(k, 0.0) * r
        return (total, parts) if return_parts else total
