# Reward-Posterior Test-Time Adaptation for Cross-Subject EMG Sequence Decoding

Label-free, source-free personalization of biosignal sequence decoders. A generic cross-user model is
unusable on a new subject (emg2qwerty ~51.8% CER); we adapt with **no labels** by distilling a
**reward-tilted target distribution** over decoded hypotheses into a small adapter. The contribution is
the **biosignal reward family (esp. `R_bio`)** + the **first label-free cross-user result on emg2qwerty**
— *not* the optimizer (which is reward-weighted regression, used for stability).

## Contents
- **`EXPERIMENT_PLAN.md`** — the detailed, gated, execution-ready plan (start here).
- **`reports/feasibility_review.md`** — risks + the four fixes baked into the plan.
- **`reports/deep_research_findings.md`** — verified literature/landscape (4 adversarial threads).
- **`scripts/`** — runnable skeletons:
  - `oracle_nbest_cer.py` — **Phase 0.5 decisive gate** (run first; no model needed once a cache exists).
  - `decode_nbest.py` — N-best decode + cache schema (emg2qwerty model hook = TODO).
  - `adapt/reward_posterior.py` — `q_R` + KL-distillation core (math implemented; self-test included).
  - `rewards/` — `base` (composite + z-norm), `lm_reward`, `multiview_consistency` (R_sc≈MEMO),
    `qwerty_hand_timing` (R_bio, the novel one; QWERTY→hand map implemented), `speech_articulatory`.
  - `baselines/` — `lm_rescore`, `self_training`, `tent`, `adabn`, `memo` (the existential bake-off arms).
  - `eval/` — `metrics` (CER/WER), `recovery_fraction`, `paired_bootstrap` (all self-contained).

## Critical path (from EXPERIMENT_PLAN §4)
1. **Phase 0.5** — `oracle_nbest_cer.py`: is there headroom in the N-best? (kill if oracle CER ≳40%).
2. **Phase 0.6** — does the `R_bio` hand-evidence head transfer cross-user? (else demote `R_bio`).
3. **Phase 1 bake-off** — reward-posterior vs LM-self-training + MEMO/TENT/AdaBN + Euclidean align.
   Go/no-go: beat self-training **and** best cheap TTA, recover >25% of the gap, with `R_sc`/`R_bio`
   adding beyond `R_lm` (paired bootstrap across users). Else pivot (§6).

## Run the self-contained checks
```bash
cd research/reward_posterior_tta/scripts
PYTHONPATH=. python adapt/reward_posterior.py     # q_R / KL self-test
PYTHONPATH=. python rewards/qwerty_hand_timing.py  # QWERTY hand-map self-test
python eval/recovery_fraction.py --zeroshot 0.518 --method 0.40 --personalized 0.069
```

*AI-assisted research disclosure: literature mapped/verified via a multi-agent deep-research pass; the
optimizer is reward-weighted regression (Peters & Schaal 2007; Levine 2018), deliberately not claimed as
novel. See `reports/` for the honest novelty boundary.*
