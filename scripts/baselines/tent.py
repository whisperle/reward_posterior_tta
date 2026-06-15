"""TENT (Wang et al. 2021) — entropy-minimization TTA baseline.
Adapt only norm affine params by minimizing prediction entropy on the target user's unlabeled stream.
"""
from __future__ import annotations
from typing import Callable, List
import torch, torch.nn.functional as F

def tent_step(predict_logits: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor,
              params: List[torch.nn.Parameter], lr: float = 1e-3) -> None:
    opt = torch.optim.Adam(params, lr=lr); opt.zero_grad()
    p = F.softmax(predict_logits(x), dim=-1).clamp_min(1e-9)
    (-(p * p.log()).sum(-1).mean()).backward(); opt.step()
# TODO: bind to emg2qwerty backbone; collect only BatchNorm/LayerNorm affine params.
