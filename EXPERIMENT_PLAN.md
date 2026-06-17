# Detailed Experiment Plan — Reward-Posterior Test-Time Adaptation for Cross-Subject EMG Sequence Decoding

> ⚠️ **SUPERSEDED by `EXPERIMENT_PLAN_v2.md` (2026-06-16).** Phases 0/0.5/0.6 were executed: Phase 0.5
> = KILL (no N-best headroom → post-hoc reward re-ranking is structurally capped), Phase 0.6 = GO
> (coarse hand-evidence transfers cross-user, AUC 0.994). v2 pivots from post-hoc re-ranking to
> **pre-decode biosignal adaptation** + a **label-granularity transfer-gap** characterization. This v1
> is kept for history. See also `reports/research_assessment_2026-06-16.md`.

**Status:** execution-ready, fail-fast · **Prepared:** 2026-06-15 · **Primary target:** NeurIPS/ICLR/ICML main track ·
**Fallbacks:** Interspeech / ICASSP / NeurIPS D&B / workshop.
**Basis:** the user's `docs/EMG Reward Calibration Plan.md` + this session's verified deep-research (4 adversarial
threads) + the feasibility review (`reports/feasibility_review.md`). This document supersedes the roadmap in the
source plan by inserting two missing cheap kill-gates and resolving the second-benchmark conflict.

---

## 0. One-paragraph thesis (and the honest novelty boundary)

A generic cross-user sEMG sequence decoder is unusable on a new subject (emg2qwerty: ~51.8% CER) and the only fix
today needs **labeled** personalization (~6.95% CER). We adapt to a new subject **with no labels** by inducing a
**reward-tilted target distribution** over decoded hypotheses, `q_R(y|x) ∝ p_{θ0}(y|x)·exp(τ R(y,x))`, and distilling
it into a small adapter via a KL objective. **The contribution is NOT the optimizer** — `q_R` + KL distillation is
reward-weighted/advantage-weighted regression (Peters & Schaal 2007; AWR/AWAC; "RL as inference," Levine 2018), a
known and *deliberately* stable choice. **The contribution is (i) the biosignal-specific reward family — especially
`R_bio` — and (ii) the first label-free cross-subject sequence-decoding result on emg2qwerty.** Everything in this
plan is built to prove that `R_sc + R_bio` add real signal beyond `R_lm` and beat LM-self-training + the strongest
cheap TTA baselines; if they don't, the project pivots to a characterization paper using the same infrastructure.

---

## 1. What changed vs the source plan (feasibility fixes baked in)

| # | Fix | Why |
|---|---|---|
| F1 | **Add Phase 0.5 — oracle N-best CER gate** | At 51.8% CER the N-best is mostly garbage; if the right hypothesis isn't in the set, *no reward can recover it*. Decisive, ~1 day, currently missing. |
| F2 | **Add Phase 0.6 — cross-user transfer of the `R_bio` evidence head** | `R_bio` relies on source-trained hand/articulatory heads that themselves suffer the cross-user shift. Test they transfer before building on them. |
| F3 | **Add MEMO to baselines** | `R_sc` (augmentation consistency) ≈ MEMO (Zhang et al. 2022). MEMO is the baseline that most directly threatens `R_sc`; TENT/AdaBN don't cover it. |
| F4 | **Reposition `q_R` as RWR/AWR, not a novel framework** | A reviewer who knows RWR/AWR reads §3 as "RWR + self-training." Novelty must sit on rewards + result. |
| F5 | **Resolve the facial-speech second benchmark** | Our own experiments showed facial-speech EMG open-content decoding hits a *data wall* (unseen-sentence ≈100% WER; only repeated-sentence/closed-set decodes). The strict open-vocab protocol the plan demands is likely infeasible there → demote facial speech to a *closed-set cross-subject* result and make **EMGBench (non-text, no-LM)** the mandatory generalization benchmark. |
| F6 | **Report absolute CER + CI alongside recovery fraction** | 25% recovery of a 45-pt gap is still ~40% CER (unusable); don't let "recovery" read as "solved." |

---

## 2. Benchmarks & roles (resolved)

| Benchmark | Role | Status | Protocol |
|---|---|---|---|
| **emg2qwerty** (arXiv:2410.20081) | **Main** quantitative claim + method validation | Mandatory | Standard held-out-user (100 train / 8 held-out; extend to leave-user-out for final table); label-free adaptation per held-out user; **labels only for eval**; HP tuned only on source-val users. |
| **EMGBench** (arXiv:2410.23625) or another public **non-text** EMG OOD task | **Mandatory generalization** (replaces facial-speech as the load-bearing 2nd benchmark) | Run after the emg2qwerty gate | No-LM setting: `R = β R_sc + γ R_temporal/bio`. Proves the method is not an LM-text decoder. |
| **Facial sEMG speech** (this project's corpus) | **Secondary / qualitative**, *closed-set cross-subject* only | Optional, honest-scoped | Repeated-sentence cross-subject personalization (the only regime that decodes; open-vocab is blocked by the data wall — state this explicitly). Do **not** claim open-vocab transfer here. |

> **Rationale for F5:** the source plan made facial speech "mandatory open-vocab," but our measured results
> (`analysis/multisemg/`, `docs/semg_results_story_assessment_20260614.md`) show open-content facial-speech EMG is a
> data-quantity wall (memorization/babble). Forcing the strict §7.3 protocol there would either be closed-set (the
> trap) or ~100% WER (doomed). EMGBench answers the "is it just an LM decoder?" critique more cleanly and is feasible.

---

## 3. Method specification (precise)

### 3.1 Setup
Frozen source decoder `p_{θ0}(y|x)` (TDS-conv baseline **and** a SplashNet-class backbone, arXiv:2506.12356, for the
"strong backbone" check). New subject; unlabeled stream `{x_i}`; adapt only `φ` = {norm affine + a small bottleneck/
LoRA adapter}. No source data needed at test time (source-free).

### 3.2 Reward-tilted target & objective
Per input `x`, decode N-best `Y_N(x)` (beam + char-LM). Composite reward `R(y,x)=α R_lm + β R_sc + γ R_bio` (each
component **z-normalized per adaptation batch** to prevent scale domination). Target:
```
q_R(y|x) ∝ p_{θ0}(y|x) · exp(τ R(y,x))      (renormalized over Y_N(x))
```
Adapter update (one E-step compute `q_R`, M-step fit; iterate online over the stream):
```
min_φ  E_x [ KL( q_R(·|x) || p_{θ0+φ}(·|x) ) ]  +  λ · E_x [ KL( p_{θ0+φ}(·|x) || p_{θ0}(·|x) ) ]
```
Term 1 distills the reward-tilted posterior; term 2 anchors to source (anti-collapse). Both KLs are over `Y_N(x)`
(tractable). **Ablate** soft-`q_R` vs hard-pseudo-label (top-1 of `q_R`) to show the distributional form helps.

### 3.3 Reward components
- **`R_lm`** — char/word LM log-prob (benchmark KenLM). *Baseline component, not novelty.*
- **`R_sc`** — multi-view consistency: `R_sc(y,x)=mean_k log p_{θ0}(y|a_k(x))` over EMG augmentations `a_k`
  {channel dropout, gain jitter, time-warp, temporal shift, band masking}. *MEMO-adjacent → must beat MEMO.*
- **`R_bio` (emg2qwerty)** — `R_hand + R_time`:
  - `R_hand = −CE(h_y(t), ĥ_x(t))`: `h_y` = left/right-hand sequence implied by the candidate text via QWERTY layout
    + CTC alignment; `ĥ_x` = a **source-trained per-frame hand-evidence head** on the bilateral bands. *(Gated by F2.)*
  - `R_time = −Σ_i |Δt_i(y,x) − μ_src(c_i,c_{i+1})|`: inter-key intervals vs source transition-time priors.
- **`R_bio` (facial speech, secondary)** — phoneme-duration plausibility + articulatory-class agreement (source-trained
  broad-class heads: vowel/consonant, nasal/fricative/plosive, place). Only used in the closed-set facial result.
- **EMGBench (no LM)** — `R = β R_sc + γ R_temporal` (temporal smoothness / label-transition priors). The generality test.

---

## 4. Experimental phases, gates, and exit criteria

### Phase 0 — Anchors & infra (Week 1)
- Reproduce/obtain: generic zero-shot (≈51.78% CER+LM), LM-rescored, labeled-personalization skyline (≈6.95%),
  SplashNet-class backbone (≈35.7% generic). Build the **N-best cache** (`scripts/decode_nbest.py`).
- Implement `eval/`: CER/WER, recovery fraction, paired bootstrap CIs.

### Phase 0.5 — ⚠️ Oracle N-best gate (Week 1, ~1 day) — **F1**
- For each held-out user, compute **oracle N-best CER** = min over `Y_N(x)` of CER(hyp, ref), for N∈{10,50,100,200}.
- **KILL if** oracle N-best CER ≳ 40% at feasible N (no headroom — reward-posterior can only re-weight what's there).
- **GO if** oracle ≤ ~30% (substantial headroom) → record the N to use downstream.

### Phase 0.6 — ⚠️ `R_bio` evidence-head transfer gate (Week 1–2, ~1–2 days) — **F2**
- Train the source hand-evidence head `ĥ`; measure per-frame hand-classification AUC/accuracy on **held-out users**.
- **KILL/down-weight `R_bio`** if cross-user hand-evidence AUC is near chance (then `R_bio` is circular). **GO** if it
  retains useful signal (e.g. AUC ≥ ~0.7 cross-user) → `R_hand` is a real reward.

### Phase 1 — DECISIVE BAKE-OFF (Weeks 2–4) — the go/no-go
Per held-out user, label-free, compare (all in `scripts/baselines/` + `scripts/adapt/`):
| Arm | role |
|---|---|
| no-adapt | floor |
| LM rescoring (no weight update) | decoding-only floor |
| **LM-reranked pseudo-label self-training** | the "RL-in-disguise" baseline |
| confidence-filtered self-training | stronger self-training |
| TENT (entropy-min) | cheap generic TTA |
| **MEMO (augmentation-consistency)** — **F3** | the baseline that threatens `R_sc` |
| AdaBN (norm-stat) | cheap signal-shift TTA |
| Euclidean/subspace alignment | EMG cross-subject UDA |
| **Reward-Posterior TTA (ours)** | proposed |
| labeled personalization | skyline |

**GO criteria (pre-registered, all must hold):** ours (1) beats LM rescoring; (2) beats LM self-training; (3) beats
the best cheap TTA (MEMO/TENT/AdaBN); (4) `Recovery = (CER_zs − CER_ours)/(CER_zs − CER_pers) > 25%`
(strong ≥ 35%); (5) ablation shows `R_sc` and/or `R_bio` add beyond `R_lm`, with paired-bootstrap CIs across users.
Report **absolute CER + CI** next to recovery (F6). **Else → pivot (§6).**

### Phase 2 — Reward ablation = the contribution (Weeks 5–6)
Waterfall: `R_lm` → `+R_sc` → `+R_bio`; hard vs soft `q_R`; adapter-only vs full-model; N-best depth; τ, λ, augmentation
set. **Desired:** `R_lm`-only ≈ self-training < `+R_sc` < `+R_sc+R_bio`; full > MEMO/AdaBN/self-training. If `+R_bio`
doesn't beat `R_lm+R_sc`, the paper is a MEMO+LM paper, not a new method — say so.

### Phase 3 — Generality (Weeks 6–7) — **EMGBench (mandatory), facial speech (secondary)**
- EMGBench no-LM: does `R_sc+R_temporal` adaptation beat the same baselines? Proves not-just-LM.
- Facial speech: closed-set cross-subject personalization, label-free; PER/CER/WER, honest scope note (open-vocab blocked).

### Phase 4 — Scaling, robustness, analysis (Weeks 7–8+)
Strong-backbone repeat; adaptation-data-efficiency curve (CER vs minutes unlabeled); per-user variance & failure cases
(reward↑ but CER↑); online vs offline; full leave-user-out final table with paired bootstrap.

---

## 5. Metrics & statistics (iron rules)
- Primary: **cross-user CER** (label-free adapt) + **recovery fraction** + **absolute CER with per-user 95% CI**.
- Significance: **paired bootstrap across users** (mirror emg2qwerty's p<.005 rigor); report per-user distributions.
- **HP tuning ONLY on source-validation users** — never on target users (TTA-pitfalls literature, Zhao et al. 2023).
- Same N-best depth / LM / decode settings across all arms; control CTC-only vs +LM.

## 6. Pivot ladder (decide fast)
- Phase 0.5 fail (no N-best headroom) → reframe to a **decoding/oracle-gap study** or stop.
- Phase 1 fail (lose to self-training/MEMO) → **phenomenon paper**: "when does reward-based label-free adaptation help
  biosignal sequence decoding? a controlled study" (NeurIPS "insight from evaluating existing methods" clause), same infra.
- Phase 1 pass but Phase 2 `R_bio` adds nothing → honest **MEMO+LM TTA for biosignal decoding** (Interspeech/D&B tier).

## 7. Venue mapping
- Pass Phase 1+2 + EMGBench generality + strong backbone → **main-track-shaped** (reward family + first label-free
  cross-user result; emg2qwerty as testbed; rides the TTRL/test-time-RL wave, distinct in modality + reward).
- Real-but-modest / single-strong-benchmark → **Interspeech/ICASSP** or **NeurIPS D&B**.
- Naming discipline: contribution = *the biosignal reward + the result*, never "we applied RL to emg2qwerty."

## 8. Compute & timeline
8-week critical path (Phases 0–3); 8 held-out users for the gate (don't run all 108 until after Phase 1); full
leave-user-out + strong backbone in Phase 4. Heavy but feasible on the existing SLURM setup; N-best caching makes
reward iteration cheap.

## 9. Code layout (this folder)
```
research/reward_posterior_tta/
  EXPERIMENT_PLAN.md                 (this file)
  reports/{feasibility_review, deep_research_findings}.md
  scripts/
    decode_nbest.py                  N-best decode + cache
    oracle_nbest_cer.py              Phase 0.5 gate (decisive, cheap)
    rewards/{base,lm_reward,multiview_consistency,qwerty_hand_timing,speech_articulatory}.py
    adapt/reward_posterior.py        q_R + KL-distillation adapter update
    baselines/{lm_rescore,self_training,tent,adabn,memo}.py
    eval/{metrics,recovery_fraction,paired_bootstrap}.py
```
Scripts are framework-agnostic skeletons with the math implemented where self-contained (reward-posterior, reward
combination, recovery fraction, bootstrap) and clearly-marked `TODO` hooks where the emg2qwerty model/repo plugs in.

## 10. Immediate action items (Week 1)
1. Clone emg2qwerty repo + generic checkpoint; wire `decode_nbest.py`.
2. **Run `oracle_nbest_cer.py` (Phase 0.5) — this is the first decision.**
3. Train + cross-user-test the hand-evidence head (Phase 0.6).
4. Stand up `eval/` + the self-training & MEMO baselines.
5. Only then implement the reward-posterior adapter and run the Phase-1 bake-off.

---
*AI-assisted research disclosure: literature mapped/verified via a multi-agent deep-research pass (4 adversarial
threads, this session); per-source confidence retained in `reports/deep_research_findings.md` and memory
`rl-emg2qwerty-analysis`. Key verified anchors: emg2qwerty 2410.20081 (51.78→6.95% CER), SplashNet 2506.12356,
LM-feedback ASR adaptation 2506.11091 (pre-emption), TTRL 2504.16084, MEMO (Zhang 2022), RWR (Peters & Schaal 2007),
RL-ASR survey (CSL 2024), EMGBench 2410.23625.*
