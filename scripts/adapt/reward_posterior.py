"""Reward-posterior test-time adaptation — core objective (framework-agnostic torch math).

q_R(y|x)  propto  p_theta0(y|x) * exp(tau * R(y,x))     (renormalized over the N-best set)
loss      =  KL( q_R || p_{theta0+phi} )  +  lambda * KL( p_{theta0+phi} || p_theta0 )

Honest positioning (reports/feasibility_review.md F4): this objective is reward-/advantage-weighted
regression (Peters & Schaal 2007; "RL as inference", Levine 2018) restricted to the N-best set — a
DELIBERATELY STABLE optimizer, NOT the paper's novelty. The novelty is the reward family (R_bio) and
the first label-free cross-user result. Update only `phi` = {norm affine + small/LoRA adapter}.

This module is model-agnostic: it operates on per-hypothesis log-probs. Plug your emg2qwerty model in
via `score_hypotheses(model, x, hyps) -> Tensor[N]` (sum of token log-probs / CTC log-prob).
"""
from __future__ import annotations
from typing import Callable, List, Sequence
import torch
import torch.nn.functional as F


def reward_posterior(source_logp: torch.Tensor, rewards: torch.Tensor, tau: float) -> torch.Tensor:
    """q_R over the N-best set. source_logp,[N] (frozen model); rewards,[N] (z-normed). Returns q,[N]."""
    return F.softmax(source_logp + tau * rewards, dim=-1)


def adaptation_loss(q_R: torch.Tensor,
                    adapted_logp: torch.Tensor,
                    source_logp: torch.Tensor,
                    lam: float) -> torch.Tensor:
    """KL(q_R || p_phi) + lam * KL(p_phi || p0), all over the N-best set.

    adapted_logp,[N] requires grad (depends on phi); q_R,[N] and source_logp,[N] are detached targets.
    """
    log_p_phi = F.log_softmax(adapted_logp, dim=-1)
    p_phi = log_p_phi.exp()
    log_p0 = F.log_softmax(source_logp, dim=-1)
    # KL(q_R || p_phi) = sum q (log q - log p_phi)
    kl_distill = (q_R * (torch.log(q_R.clamp_min(1e-9)) - log_p_phi)).sum()
    # anchor KL(p_phi || p0) = sum p_phi (log p_phi - log p0)
    kl_anchor = (p_phi * (log_p_phi - log_p0)).sum()
    return kl_distill + lam * kl_anchor


def adapt_one_user(
    nbest_per_trial: Sequence[List[str]],
    inputs_per_trial: Sequence[object],
    score_hypotheses: Callable[[object, List[str]], torch.Tensor],   # (model_state) -> logp[N], frozen
    score_hypotheses_adapt: Callable[[object, List[str]], torch.Tensor],  # adapted -> logp[N], grad
    reward_fn: Callable[[object, List[str]], torch.Tensor],          # composite z-normed reward[N]
    adapter_params: List[torch.nn.Parameter],
    tau: float = 1.0,
    lam: float = 1.0,
    lr: float = 1e-3,
    steps: int = 1,
) -> None:
    """One adaptation pass over a user's unlabeled trials. Online variant: call per streaming batch.

    Caller supplies closures binding the (frozen) source model and the (phi-adapted) model. Only
    `adapter_params` receive gradients. Pre-cache source_logp + rewards (they don't depend on phi).
    """
    opt = torch.optim.Adam(adapter_params, lr=lr)
    # E-step: fixed targets from the frozen model + reward.
    targets = []
    for hyps, x in zip(nbest_per_trial, inputs_per_trial):
        if len(hyps) < 2:
            continue
        with torch.no_grad():
            s_lp = score_hypotheses(x, hyps)
            r = reward_fn(x, hyps)
            q = reward_posterior(s_lp, r, tau)
        targets.append((x, hyps, s_lp.detach(), q.detach()))
    # M-step: fit the adapter to q_R (optionally iterate).
    for _ in range(steps):
        for x, hyps, s_lp, q in targets:
            opt.zero_grad()
            a_lp = score_hypotheses_adapt(x, hyps)
            loss = adaptation_loss(q, a_lp, s_lp, lam)
            loss.backward()
            opt.step()


# --- self-test on synthetic data (no model needed) -------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    N = 8
    source_logp = torch.randn(N)
    rewards = torch.randn(N)
    rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-6)  # per-batch z-norm
    q = reward_posterior(source_logp, rewards, tau=2.0)
    # a "perfectly adapted" model that matches q should give ~0 distill KL:
    adapted = torch.log(q.clamp_min(1e-9))
    loss = adaptation_loss(q, adapted, source_logp, lam=0.0)
    print(f"q_R = {q.numpy().round(3)}")
    print(f"distill KL when p_phi==q_R (should be ~0): {loss.item():.4e}")
    assert loss.item() < 1e-4
    print("reward_posterior self-test OK")
