# Feasibility Review — Reward-Posterior TTA for Cross-Subject EMG Sequence Decoding

**Date:** 2026-06-15 · **Reviews:** `docs/EMG Reward Calibration Plan.md` (the user's updated plan).

## Verdict
Engineering-feasible and well-structured; the scientific bet is the same low-to-moderate one, correctly gated. Three
fixes needed before Week 1, and one structural problem (the facial-speech second benchmark) must be resolved.

## Strengths
- Method-first framing (not "RL for EMG"); §11 internalizes the deep-research warnings.
- Reward-posterior + KL distillation instead of REINFORCE → stable, low-variance, adapter-only (avoids the
  credit-assignment wall the team's silent-speech RL hit).
- Decisive bake-off + ablation pattern (§5–6) and pre-registered kill criteria are rigorous and honest.

## Risks (ranked) + fixes
1. **"Reward-posterior framework" is not novel.** `q_R ∝ p·exp(τR)` + KL distillation = reward-/advantage-weighted
   regression (Peters & Schaal 2007; AWR/AWAC; "RL as inference," Levine 2018). → Position as a stable optimizer;
   novelty = biosignal rewards + first label-free cross-user result. (Plan F4.)
2. **`R_lm` ≈ LM self-training; `R_sc` ≈ MEMO** (Zhang et al. 2022, augmentation-consistency TTA). Only **`R_bio`**
   has no close twin. → Add MEMO to baselines (Plan F3); the ablation must show `+R_bio` beats `R_lm+R_sc`, else it's
   a MEMO+LM paper.
3. **Missing cheap gate: oracle N-best ceiling.** At 51.8% CER the N-best is mostly garbage; reward-posterior can only
   re-weight what's in the set. → Phase 0.5 oracle-N-best-CER gate (Plan F1) — the single cheapest decisive check,
   absent from the source plan.
4. **`R_bio` relies on source-trained evidence heads that suffer the cross-user shift** — weakest exactly where needed.
   → Phase 0.6 transfer gate on the hand-evidence head (Plan F2).
5. **Facial-speech second benchmark conflicts with measured results.** This project established open-content
   facial-speech EMG hits a data-quantity wall (unseen-sentence ≈100% WER; only closed-set repeated-sentence decodes).
   The plan's strict open-vocab §7.3 protocol is therefore likely infeasible there. → Make **EMGBench (non-text,
   no-LM)** the mandatory generalization benchmark; demote facial speech to a closed-set cross-subject result with an
   explicit scope note (Plan F5).
6. **Recovery fraction can mislead.** 25% recovery of a 45-pt gap ≈ 40% CER (unusable). → Report absolute CER + per-user
   CI alongside recovery (Plan F6).

## Smaller notes
- Compute heavy but feasible; the 8-held-out-user protocol suffices for the gate — don't run all 108 until after Phase 1.
- HP-tuning only on source-validation users is correct and crucial (TTA-pitfalls literature) — keep iron.

## Critical-path change
Insert **Phase 0.5 (oracle N-best)** and **Phase 0.6 (R_bio transfer)** before the Week-4 gate; add **MEMO** to the
baselines; **resolve the second benchmark to EMGBench** before writing reward code. These four are the cheapest moves
that most change the odds.
