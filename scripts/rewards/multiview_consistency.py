"""R_sc — multi-view self-consistency reward over content-preserving EMG augmentations.

R_sc(y,x) = mean_k log p_theta0(y | a_k(x))     (augmentation-averaged hypothesis log-prob)

NOTE (feasibility F3): this is MEMO-adjacent (Zhang et al. 2022, augmentation-consistency TTA). It is
biosignal-specific only via the AUGMENTATIONS (channel dropout, gain jitter, time-warp, band masking).
It MUST be benchmarked against MEMO; its standalone novelty is weak. The model hook is injected.
"""
from __future__ import annotations
from typing import Callable, List
import torch


def channel_dropout(x: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    mask = (torch.rand(x.shape[-1], generator=gen) > p).float()
    return x * mask


def gain_jitter(x: torch.Tensor, sigma: float, gen: torch.Generator) -> torch.Tensor:
    return x * (1.0 + sigma * torch.randn(x.shape[-1], generator=gen))


def time_shift(x: torch.Tensor, max_shift: int, gen: torch.Generator) -> torch.Tensor:
    s = int(torch.randint(-max_shift, max_shift + 1, (1,), generator=gen).item())
    return torch.roll(x, shifts=s, dims=0)


DEFAULT_AUGS = [
    lambda x, g: channel_dropout(x, 0.2, g),
    lambda x, g: gain_jitter(x, 0.1, g),
    lambda x, g: time_shift(x, 5, g),
]


class MultiViewConsistencyReward:
    name = "R_sc"

    def __init__(self,
                 hyp_logprob_fn: Callable[[object, List[str]], torch.Tensor],  # (x_view, hyps)->logp[N], frozen model
                 augs=DEFAULT_AUGS, n_views: int = 4, seed: int = 0):
        self.hyp_logprob_fn = hyp_logprob_fn
        self.augs = augs
        self.n_views = n_views
        self.gen = torch.Generator().manual_seed(seed)

    def score(self, x: torch.Tensor, hyps: List[str]) -> torch.Tensor:
        acc = torch.zeros(len(hyps))
        for _ in range(self.n_views):
            aug = self.augs[int(torch.randint(len(self.augs), (1,), generator=self.gen).item())]
            acc = acc + self.hyp_logprob_fn(aug(x, self.gen), hyps)
        return acc / self.n_views
