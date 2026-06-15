"""MEMO baseline (Zhang et al. 2022) — the cheap TTA that most directly threatens R_sc.

Adapt norm/affine params per input by minimizing the entropy of the MARGINAL prediction over augmented
views: p_bar = mean_k p_phi(y | a_k(x)); loss = H(p_bar). No labels. This is the head-to-head for R_sc:
if MEMO matches reward-posterior, the R_sc contribution is not real. Implement the augmentation set
identical to rewards/multiview_consistency.DEFAULT_AUGS for a fair comparison.
"""
from __future__ import annotations
from typing import Callable, List
import torch
import torch.nn.functional as F


def memo_step(predict_logits: Callable[[torch.Tensor], torch.Tensor],  # x_view -> token logits [T,V]
              x: torch.Tensor, augs: List[Callable], params: List[torch.nn.Parameter],
              lr: float = 1e-3, n_views: int = 4, gen: torch.Generator = None) -> None:
    gen = gen or torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(params, lr=lr)
    opt.zero_grad()
    probs = []
    for _ in range(n_views):
        aug = augs[int(torch.randint(len(augs), (1,), generator=gen).item())]
        probs.append(F.softmax(predict_logits(aug(x, gen)), dim=-1))
    p_bar = torch.stack(probs).mean(0).clamp_min(1e-9)        # marginal over views
    entropy = -(p_bar * p_bar.log()).sum(-1).mean()           # H(p_bar)
    entropy.backward()
    opt.step()
# TODO: bind predict_logits to the emg2qwerty backbone; update only norm affine params.
