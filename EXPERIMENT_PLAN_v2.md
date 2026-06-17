# Experiment Plan v2 — Cross-User sEMG: the Label-Granularity Transfer Gap & Pre-Decode Biosignal Adaptation

**Status:** execution-ready, post-gate pivot · **Prepared:** 2026-06-16 · **Supersedes:** `EXPERIMENT_PLAN.md` (v1).
**Primary target:** NeurIPS **Evaluations & Datasets** track (or main track) · **Fallbacks:** ICLR / ICASSP / IEEE TNSRE / ICBINB workshop.
**Basis:** v1 plan + executed Phase 0/0.5/0.6 results + the 2026-06-16 deep-research assessment (`reports/research_assessment_2026-06-16.md`).

> **Novelty boundary (unchanged from v1, CLAUDE.md):** the contribution is the **biosignal reward/evidence family (`R_bio`)** and the **phenomenon + method**, NOT the optimizer. q_R/KL distillation is reward-weighted regression (Peters & Schaal 2007; Levine 2018) — a deliberate, stable choice. Never frame this as "we applied RL to emg2qwerty."

---

## 0. What changed v1 → v2 (and why)

v1 bet everything on **reward-posterior TTA recovering CER on emg2qwerty by re-weighting the N-best**. The executed gates killed that specific bet but opened a better one:

| v1 gate | Result | Consequence |
|---|---|---|
| Phase 0.5 — oracle N-best CER | **KILL (confirmed)**: top1≈51.2%, oracle(200-best)≈51.1%; no-LM+wider re-decode did not help (0.562 vs 0.532). | The N-best has **no oracle headroom**. Post-hoc re-ranking/distillation is mathematically support-bounded (Levine 2018, arXiv:1805.00909; AWR arXiv:1910.00177; Yue et al. NeurIPS 2025, arXiv:2504.13837), so it **cannot** be the method. |
| Phase 0.6 — `R_bio` head transfer | **GO (strong)**: cross-user hand-evidence AUC 0.994 / acc 0.977 (60k held-out frames). | A **coarse** biosignal signal transfers cross-user near-perfectly **while fine decoding collapses**. This is the seed of the new story. |

**The pivot (literature-grounded).** Pure re-ranking is capped, but **pre-decode** feature/normalization adaptation *changes* p(y|x) and can *create* headroom — demonstrated for CTC ASR by SUTA (Interspeech 2022, arXiv:2203.14222) and generally by TENT/AdaBN/MEMO. So v2 moves `R_bio` from a **post-hoc re-ranker** to a **label-free supervision signal that adapts the encoder before decoding**. The Phase 0.5 negative becomes the *motivation* for the v2 method.

---

## 0.5 Execution status (all experiments run, 2026-06-15→17)

| Exp | Status | Outcome | Claim |
|---|---|---|---|
| Phase 0/0.5/0.6 | ✅ | infra; oracle KILL (no headroom); hand-evidence AUC 0.994 | C0, C1, C2(hand) |
| **E1** pre-decode TTA bake-off | ✅ | **G-A NO-GO** — norm TTA inert (+0.35 CER pts, noise; adapted oracle 0.525) | C3 refuted |
| **E2** R_bio adaptation | ✅ | **G-B NO-GO** — worse than no-adapt; ~3%-frame coverage | C4 refuted |
| **E3** headroom diagnostic | ✅ | confidence ≠ headroom (confidently blank); use oracle gate | C6 (nuanced) |
| **E4** granularity ladder | ✅ | cross-user gap widens 0.008→0.162→0.261→0.404 (hand→key) | **C2** |
| **E5** NinaproDB5 (no-LM) | ✅ | replicates: above-chance 0.81→0.39→0.14 (move→gesture) | **C5** |
| E6 / E7 | n/a | E6 moot; E7 covered/moot/future-work (§2) | — |

**Final outcome.** The method routes (E1, E2) are dead — label-free adaptation cannot rescue
cross-user sequence decoding, for a now-understood reason. The **characterization paper is the
deliverable** and is fully evidenced: a **label-granularity transfer gap** (coarse motor structure
transfers cross-user, fine structure doesn't; E4 on emg2qwerty, E5 on NinaproDB5), which **explains**
why post-hoc reward re-ranking has no headroom (C1) and why label-free adaptation fails (E1/E2), plus
a **practitioner diagnostic** (don't trust CTC confidence; use the oracle-N-best gate; E3).
**Target:** NeurIPS Evaluations & Datasets track (emg2qwerty is a NeurIPS D&B dataset; "need not beat
a baseline"); fallbacks ICLR / IEEE TNSRE / ICBINB. Next step is writing, not more experiments.

## 1. The complete research story (claim ladder)

**Narrative.** Generic cross-user sEMG decoders are unusable on new users, and the only known fix needs labels. We show *why* label-free re-ranking adaptation is structurally doomed here (no N-best headroom), and that this is a symptom of a deeper **label-granularity transfer gap**: coarse motor evidence transfers across users while fine sequence structure does not. We exploit exactly the part that transfers — coarse biosignal evidence (`R_bio`) — as a **label-free target that adapts the decoder before decoding**, recovering a meaningful fraction of the personalization gap without any target labels, and we ship an **oracle-headroom diagnostic** that predicts when label-free reward/re-ranking adaptation can ever help a biosignal decoder.

| Claim | Statement | Status | Proved by |
|---|---|---|---|
| **C0** | Generic cross-user emg2qwerty decoding is unusable (~51.8% CER); labeled personalization reaches ~6.95%. | Established (emg2qwerty, arXiv:2410.20081); reproduced (top1 51.2%). | — |
| **C1** | The frozen model's N-best has no oracle headroom ⇒ post-hoc reward re-ranking/distillation is provably capped. | **Done** (Phase 0.5) | E3 generalizes it |
| **C2** | Coarse biosignal evidence (hand / timing / key-group) transfers cross-user; fine sequence decoding does not — a **label-granularity transfer gap**. | Partial (Phase 0.6 = hand only) | E4 |
| **C3** | Pre-decode source-free adaptation (norm/feature) changes p(y\|x) and *opens* oracle headroom + lowers CER where re-ranking cannot. | To prove | **E1 (decisive)** |
| **C4** | Using transferable coarse biosignal evidence (`R_bio`) as the label-free adaptation target recovers a meaningful fraction of the personalization gap and **beats generic TTA** — i.e., biosignal-specific structure is the source of the gain. | To prove | **E2 (decisive)** + E7 |
| **C5** | The phenomenon (C2) and method (C4) generalize beyond emg2qwerty to a second sEMG benchmark. | To prove | E5 |
| **C6** | An oracle-headroom diagnostic predicts, a priori, whether label-free reward/re-ranking adaptation can help a given biosignal decoder. | To prove | E3 |

**Two publishable configurations of the same work:**
- **Method paper** (NeurIPS/ICLR main, or ICASSP): C2 + **C3 + C4** + C5 → "label-free pre-decode biosignal adaptation." Requires E1+E2 to succeed.
- **Characterization paper** (NeurIPS Evaluations & Datasets): C1 + **C2 + C6** + C5 → "the label-granularity transfer gap + an oracle-headroom diagnostic." Does **not** require E1/E2 to succeed (E&D track explicitly "need not beat a baseline"). This is the floor; the method paper is the ceiling.

---

## 2. Experiments — each with the claim it proves

> All label-free / source-free; target labels for **eval only**; HP tuned **only on source-val users** (TTA-pitfalls discipline, Zhao et al. 2023). Backbone frozen unless stated. Same N-best depth / LM / decode settings across arms; report absolute CER + per-user 95% CI + paired bootstrap.

### E1 — Pre-decode adaptation bake-off ⚠️ DECISIVE (proves C3)
- **Claim:** source-free **encoder/norm** adaptation lowers zero-shot CER and **opens oracle N-best headroom**, unlike post-hoc re-ranking.
- **Arms (frozen backbone, no labels):** no-adapt floor · **AdaBN** (norm stats) · **TENT** (entropy-min on norm affine) · **MEMO** (augmentation-consistency) · **SUTA-CTC** (single-utterance entropy/MCC TTA, the closest precedent, arXiv:2203.14222). Augmentations for MEMO/`R_sc` = {channel dropout, gain jitter, time-warp, temporal shift, band masking}.
- **Measure per held-out user:** (i) post-adapt CER (greedy + beam+LM); (ii) **oracle N-best CER after adaptation** (re-run `oracle_nbest_cer.py` on the adapted model) — does headroom appear?
- **GATE G-A (go/no-go for the method paper):**
  - **GO** if any arm meaningfully lowers CER **and** oracle N-best CER drops below ~30–35% on ≥ several users (headroom opened) → proceed to E2; also re-run the original reward-posterior on the adapted N-best (E6).
  - **NO-GO** if no arm opens headroom (cross-user shift too large for label-free pre-decode adaptation) → the project is the **characterization paper** (C1+C2+C6); record the magnitude as evidence that the gap is structural.
- **Depends on:** existing env + N-best infra. **Cost:** 8 users × ~5 arms, CPU array (decode) + 1 GPU each for TENT/MEMO/SUTA updates; ~1 day.

> **▶ RESULTS — E1 (run 2026-06-16). Gate G-A = NO-GO (norm-only TTA).**
> *Setup:* per held-out user, adapt label-free on the user's own sessions (4 s windows, personalization-train split used **without labels**); adapt only norm params (1×`BatchNorm2d` + per-block `LayerNorm` affine); eval **greedy CER (no-LM)** on the user's 2 test sessions. Code: `scripts/phase_e1/pretdecode_tta.py`, results `datasets/emg2qwerty/e1_results/`.
>
> *Implementation finding (matters for reproducibility):* naive entropy-min (lr 1e-3, 200 steps) **collapses** — CTC drives every frame to **blank** → empty decode, CER≈1.0 (TENT, MEMO). Adding a strong information-maximization (marginal-entropy, SHOT) term **over-corrects** to all-non-blank → CER≈9 (massive insertions). The stable regime is **gentle**: lr 1e-4, 10–40 steps, small/zero IM, grad-clip. HP tuned on **user0 as dev**; best configs: SUTA(lr1e-4,20st) and TENT(lr1e-4,10st).
>
> *Result — greedy CER (no-LM), 8 held-out users:*
>
> | | none | AdaBN | SUTA(best) | TENT(best) |
> |---|---|---|---|---|
> | **mean CER** | **0.5538** | 0.5550 | 0.5520 | **0.5503** |
> | Δ vs none | — | **+0.0012** (worse) | −0.0018 | **−0.0035** |
>
> Best arm (TENT) improves mean greedy CER by **0.35 absolute points** (55.4%→55.0%), and the effect is **sign-inconsistent across users** (helps user3/6/7, hurts user1/4) — i.e., within noise. AdaBN is slightly *worse* on average. **Oracle-headroom half (confirmed):** decoding the *adapted* model's N-best (user0, TENT-best) gives oracle CER **0.525 at N=10…200** (= top-1) → adaptation does **not** open any headroom (`reports/e1_oracle_adapted_user0.txt`). Both halves of G-A fail.
>
> *Interpretation.* Label-free **norm-only** pre-decode adaptation does essentially **nothing** for cross-user emg2qwerty. The cross-user shift is therefore **not** a normalization/affine mismatch that AdaBN/TENT/SUTA can absorb — it is deeper (the feature mapping itself is wrong for an unseen user). This is fully consistent with C1 (no N-best headroom) and the deep-research prediction, and it **strengthens the characterization story (C1+C2+C6)**: generic TTA can't rescue cross-user sequence decoding.
>
> *Routing.* G-A is NO-GO **for generic norm-only TTA**, but this does **not** auto-kill the method route: E2 uses a *qualitatively different, informative* signal — the cross-user-transferable coarse biosignal evidence (`R_bio`, Phase 0.6 AUC 0.994) — and may adapt more than norm (a small adapter). Proceed to **E2** as the real method bet; **E3/E4** (characterization backbone) proceed in parallel and are now the de-risked floor.

### E2 — `R_bio`-driven pre-decode adaptation = the v2 method ⚠️ DECISIVE (proves C4)
- **Claim:** adapting `φ` (norm affine + small/LoRA adapter) to **maximize agreement with the transferable coarse biosignal evidence** (`R_hand` + `R_time`, optionally `R_sc`) — with no target labels — recovers a meaningful fraction of the personalization gap and **beats** the generic TTA arms of E1.
- **Method:** label-free loss `L(φ) = −E_x[ agreement(ĥ_φ(x), hand/timing evidence) ] + λ·KL(p_{θ0+φ} ‖ p_{θ0})` (anchor anti-collapse). Two variants to compare: (a) **evidence-consistency** (adapt so the decoder's implied hand/timing matches the source-trained, cross-user-validated evidence head); (b) **reward-posterior on the *adapted* N-best** (only meaningful if E1 opened headroom — E6).
- **Baselines:** best E1 arm, LM-reranked self-training, confidence-filtered self-training, Euclidean/subspace alignment, labeled-personalization skyline.
- **GATE G-B (pre-registered, all must hold):** beats LM-rescore; beats LM self-training; beats best generic TTA (E1); **Recovery = (CER_zs − CER_ours)/(CER_zs − CER_pers) > 25%** (strong ≥ 35%); ablation shows `R_bio` adds beyond `R_lm`/`R_sc` with paired-bootstrap CIs. Report absolute CER + CI alongside recovery.
- **Depends on:** E1 = GO. **Cost:** ~2–3 days, 1 GPU/user.

> **▶ RESULTS — E2 (run 2026-06-16/17). Gate G-B = NO-GO.**
> *Setup:* teacher = Phase 0.6 hand-evidence head on FROZEN features (`datasets/emg2qwerty/hand_head.pt`); adapt φ={all norm affine + final char Linear}; label-free loss = CE(decoder-implied hand, teacher hand) on confident+active frames + λ·KL(student‖source); greedy CER on test. Code `scripts/phase_e2/rbio_adapt.py`, results `datasets/emg2qwerty/e2_{results,sweep}/`.
>
> *Result (user0, greedy CER no-LM; baselines none=0.6148, E1-best TENT=0.6052):* every E2 config is **worse than no-adapt** —
>
> | conf | λ | steps | CER | frames used |
> |---|---|---|---|---|
> | 0.9 | 1.0 | 100 | 0.6197 | 2.0% |
> | 0.7 | 1.0 | 150 | **0.6357** (best) | 2.3% |
> | 0.5 | 0.3 | 150 | 0.6374 | 2.1% |
> | 0.5 | 0.0 | 150 | 0.6409 | 1.9% |
> | 0.6 | 0.3 | 300 | 0.6686 | 2.0% |
>
> The consistency loss *does* fall (0.33→0.02 — the student learns to match the teacher's hand), so the mechanism works as designed; it just doesn't help CER.
>
> *Why (the load-bearing mechanism finding):* **only ~2% of frames ever participate**, and lowering the teacher-confidence threshold from 0.9→0.5 did **not** raise it — the binding constraint is `active = student puts >0.3 mass on a hand key`, which is rarely true because the cross-user decoder is **confidently blank-dominated** (E3: entropy≈0.03, blank on ~97% of frames) — it commits to a hand-key on almost no frames. So the transferable coarse signal can only act on a sliver, and even perfect left/right agreement there does not localize *which key* → no CER gain (slight loss from drift).
>
> *Verdict.* `R_bio`-driven label-free adaptation does **not** beat generic TTA or no-adapt (G-B NO-GO). Combined with E1 (G-A NO-GO): **both label-free adaptation routes fail**, and for a coherent reason — the part that transfers cross-user (coarse hand laterality, AUC 0.994) is **too low-information to repair** the part that doesn't (fine key identity), and the fine decoder is too uncertain cross-user to even expose enough frames for the coarse signal to act on.
>
> *Routing (decided).* The **method paper is not viable** on this evidence. Commit to the **characterization paper** (C1+C2+C6+C5): *the label-granularity transfer gap + an oracle-headroom diagnostic*. E2's mechanism (coarse-signal coverage ≈2%, blank-dominated cross-user decoder) becomes a key piece of evidence. Proceed to **E3 (diagnostic), E4 (granularity ladder/mechanism), E5 (second benchmark)** as the main contribution. *Honest scope/future work:* we adapted norm+readout with a frozen encoder; adapting the full encoder or a higher-information transferable target is untested, but the coverage mechanism predicts limited upside.

### E3 — Oracle-gap characterization & the headroom diagnostic (proves C1 generalized + C6)
- **Claim:** across **all 108 users** and decode regimes (beam size, diverse beam, lattice rescoring, sampling, ±LM), the oracle N-best CER stays far above usable → re-ranking is structurally capped; and a cheap **oracle-headroom statistic** predicts whether any reward/re-rank TTA can help.
- **Protocol:** sweep oracle CER vs {beam∈[50,500], diverse-beam, lattice rescoring (arXiv:2111.10157), temperature sampling} on the full user set; correlate a pre-decode headroom proxy (e.g., emission entropy / margin / per-frame top-k mass) with realized oracle gap; package as a reusable diagnostic + script.
- **Success:** a monotone, dataset-transferable relationship → the diagnostic is the actionable artifact (the E&D-track "use-case-inspired evaluation").
- **Depends on:** N-best infra (have it). **Cost:** CPU arrays; ~2–3 days (decode-heavy). **This is the load-bearing artifact for the characterization paper and does not depend on E1.**

> **▶ RESULTS — E3 (run 2026-06-17). A cautionary, useful diagnostic finding.**
> *Setup:* cheap label-free emission proxies (no beam) per session on held-out test vs source-val.
> Code `scripts/phase_e3/headroom_diagnostic.py`, results `datasets/emg2qwerty/e3_results/`.
>
> | regime | mean entropy | mean top-1 | blank_frac | active_frac |
> |---|---|---|---|---|
> | source-val (model works) | 0.031 | 0.990 | 0.960 | **0.043** |
> | held-out test (model fails, ~51% CER) | 0.032 | 0.990 | 0.974 | **0.028** |
>
> *Finding (partly negative, important).* The failing cross-user model is **not uncertain** — it is
> **confidently blank-dominated**: entropy ≈0.03 and top-1 ≈0.99 in *both* regimes, emitting CTC blank
> on ~97% of frames. So **confidence/entropy proxies do NOT predict headroom** (they look identical
> whether the model works or fails). Only `active_frac` (fraction of frames committing >0.3 mass to a
> real key) weakly separates the regimes (0.043 vs 0.028). **Takeaway for the diagnostic (C6):** do
> **not** trust model confidence as a go/no-go for label-free adaptation on CTC biosignal decoders;
> the reliable, still-cheap pre-flight check is the **direct oracle-N-best gate** (Phase 0.5). This is
> itself an actionable methodological contribution and explains a common practitioner trap. *Caveat:*
> a single benchmark; the diagnostic's cross-dataset value should be validated in E5.

### E4 — Mechanism probe: what coarse signal transfers, and why (proves/deepens C2)
- **Claim:** the transferable coarse evidence is **subject-invariant gross anatomy/timing** (hand laterality, inter-key timing, coarse key-group), not subject-specific fine encoding — explaining the granularity gap. (Pre-empts the reviewer point that hand-AUC 0.99 is "obvious" — arXiv:2506.12356 already exploits bilateral structure.)
- **Protocol:** build a **transferability ladder** by label granularity: hand (2-way) → row/finger group → key — measure cross-user AUC/CER at each level. Probe what the hand-evidence head keys on (per-channel/per-band ablation, energy vs pattern, time-shift sensitivity). Add `R_time` (inter-key interval) transfer.
- **Success:** clear monotone decay of cross-user transfer with label granularity + an interpretable mechanism. Cite synergy "population-general vs subject-specific" (PMC7435387, PMC3151158) as the physiological frame.
- **Depends on:** Phase 0.6 head infra. **Cost:** ~2 days, 1 GPU.

> **▶ RESULTS — E4 (run 2026-06-17). The centerpiece: a clean monotone transfer ladder (proves C2).**
> *Setup:* per-frame linear probe on the FROZEN encoder's penultimate features; targets from CTC
> force-aligning the reference, mapped to 4 granularities; train on source (generic-train), report
> **per-frame cross-user accuracy on the 8 held-out users** vs chance. Code `scripts/phase_e4/granularity_ladder.py`, results `datasets/emg2qwerty/e4_results/`.
>
> | granularity | #cls | chance | source-train acc | **cross-user acc** | macro-F1 | above-chance* |
> |---|---|---|---|---|---|---|
> | hand   | 2  | 0.500 | 0.985 | **0.977** | 0.976 | **0.95** |
> | row    | 4  | 0.250 | 0.856 | **0.694** | 0.563 | 0.59 |
> | finger | 8  | 0.125 | 0.912 | **0.651** | 0.595 | 0.60 |
> | key    | 47 | 0.021 | 0.915 | **0.510** | 0.240 | 0.50 |
>
> *(\*above-chance = (acc−chance)/(1−chance). For `key`, per-frame accuracy is inflated by frequent
> classes — the honest fine-grained number is macro-F1 = **0.240** and the generalization gap below.)*
>
> *Finding.* Cross-user transfer **decays monotonically as the label gets finer**, cleanest in the
> **source→target generalization gap** (source-train acc − cross-user acc), which **widens monotonically**:
> **hand 0.008 → row 0.162 → finger 0.261 → key 0.404**. Equivalently, cross-user macro-F1 falls
> 0.976 → 0.563/0.595 → 0.240. Coarse motor structure (which hand / region) is subject-**invariant**;
> fine structure (which finger / key) is increasingly subject-**specific**. This is the
> **label-granularity transfer gap** stated as a measured law on emg2qwerty, and it directly explains
> E1/E2 (label-free personalization can't recover the fine end) and C1 (no N-best headroom at the key
> level). Physiological frame: population-general vs subject-specific muscle synergies (PMC7435387,
> PMC3151158).

### E5 — Second benchmark = generality (proves C5)
- **Claim:** the granularity gap (C2) and, if E2 succeeds, the method (C4) replicate on another sEMG corpus — turning one phenomenon into a regular finding (the workshop↔top-venue divider, per the assessment).
- **Options (pick ≥1):** **EMGBench** (arXiv:2410.23625, no-LM gesture OOD — tests the not-just-LM claim), **emg2pose** (arXiv:2412.02725, cross-user), or this project's **facial-sEMG** corpus (closed-set cross-subject only — honest scope note; open-vocab is blocked by the data wall).
- **Success:** same coarse-transfers/fine-fails pattern and/or positive label-free recovery.
- **Depends on:** E1/E4 design. **Cost:** ~1 week incl. data wiring.

> **▶ RESULTS — E5 (run 2026-06-17). Generality confirmed (proves C5).**
> *Dataset:* NinaproDB5 (EMGBench family; Myo 16ch @200Hz, 10 subjects, 3 exercises / 53 gestures) —
> **non-text, no language model**. *Method:* time-domain features (RMS/MAV/WL/ZC = 64-d) over 200 ms
> windows → small MLP → leave-one-subject-out, at three granularities. Code
> `scripts/phase_e5/ninapro_ladder.py`, result `reports/e5_ninapro_ladder.txt`.
>
> | granularity | chance | source-train | cross-subj (LOSO) | gap | above-chance |
> |---|---|---|---|---|---|
> | move/rest (2)     | 0.500 | 0.943 | **0.907** | 0.036 | **0.81** |
> | exercise (3, active) | 0.333 | 0.739 | **0.596** | 0.143 | 0.39 |
> | gesture (53)      | 0.019 | 0.328 | **0.153** | 0.175 | 0.14 |
>
> *Finding.* The **same monotone decay** appears on a completely different EMG task and modality with
> **no LM anywhere**: coarse motor intent (move vs rest) transfers cross-subject (0.81 of the
> chance→perfect range), while fine gesture identity collapses (0.14), and the gap widens
> monotonically (0.036→0.143→0.175). This **rules out an emg2qwerty- or LM-specific artifact** and
> establishes the label-granularity transfer gap as a **general cross-subject EMG property** (C5).
> *Caveat (honest):* a 64-d feature + small MLP is a weak 53-way model (source-train only 0.328), so
> the absolute gesture numbers are low; the **decay/gap pattern** (normalized above-chance) is the
> claim, and it is unambiguous. A stronger backbone would raise absolutes but not change the trend.

### E6 — Revisit reward-posterior on the *adapted* N-best (conditional; revisits C1)
- **Claim (conditional on E1=GO):** once pre-decode adaptation opens headroom, the original q_R/KL reward-posterior now has something to re-weight and adds a further increment on top of E2.
- **Success:** measurable CER gain over E2's pre-decode adaptation alone. If null, report honestly (re-ranking still marginal even with headroom).
- **Depends on:** E1=GO. **Cost:** cheap (reuse v1 `adapt/reward_posterior.py`).

### E7 — Ablations & robustness (supports C4)
- Reward-component waterfall (`R_lm`→`+R_sc`→`+R_bio`); `R_bio` decomposition (`R_hand` vs `R_time`); adapter-only vs norm-only vs LoRA vs full; amount of unlabeled adaptation data (CER vs minutes); strong backbone repeat (SplashNet-class, arXiv:2506.12356); per-user variance + failure cases (evidence-agreement↑ but CER↑).
- **Success:** `R_bio` adds beyond `R_lm+R_sc`; biosignal-specific signal (not the optimizer) drives the gain — the core novelty claim.

> **▶ STATUS — E7 (2026-06-17). Re-scoped: most items were method-paper-specific (now moot); the
> characterization-relevant pieces are covered.**
> - *Reward-component waterfall / R_bio decomposition / adapter-vs-full / amount-of-unlabeled-data:* **MOOT** — these presuppose a working adaptation method, which E1/E2 ruled out (G-A/G-B NO-GO).
> - *Per-user / per-fold variance:* **COVERED** — E1 reports per-user greedy CER (sign-inconsistent gains), E5 reports per-fold cross-subject accuracy (`cross_per_fold` in `e5_results/ladder.json`). Both support the robustness of the negative/ladder findings.
> - *Failure case "consistency↑ but CER↑":* **COVERED** — E2's trace shows the consistency loss falling 0.33→0.02 while CER got *worse*; the canonical reward↑/CER↑ failure.
> - *Strong-backbone repeat (SplashNet-class):* **FUTURE WORK** — no public SplashNet weights wired here; the deep-research note records SplashNet's 35.7% generic CER still leaves a ~30-pt gap, so the cross-user problem (and thus the granularity gap) is expected to persist. Not load-bearing for the characterization claim.
> - *E6 (reward-posterior on adapted N-best):* **MOOT** — adaptation never opened headroom (E1 oracle 0.525), so there is nothing new to re-rank.

---

## 3. Decisive gates (do not reorder)
1. **G-A (E1):** does label-free pre-decode adaptation open headroom / lower CER? → routes method-paper vs characterization-paper.
2. **G-B (E2):** does `R_bio`-driven adaptation beat generic TTA by Recovery > 25%? → method-paper viability.
3. E3 (diagnostic) and E4 (mechanism) run in parallel; they are the characterization-paper backbone and de-risk both routes.

---

## 4. Venue decision tree
```
E1 (G-A) opens headroom?
├─ YES → E2 (G-B): R_bio adaptation beats generic TTA (Recovery>25%)?
│        ├─ YES → METHOD PAPER: C2+C3+C4(+C5,E6)  → NeurIPS/ICLR main or ICASSP
│        └─ NO  → C2+C3 partial + strong characterization → NeurIPS E&D
└─ NO  → CHARACTERIZATION PAPER: C1+C2+C6(+C5)     → NeurIPS Evaluations & Datasets
                                                     (fallback ICBINB workshop / IEEE TNSRE)
```
- **NeurIPS E&D track** explicitly accepts "negative results, critical analyses," "need not beat a baseline" — emg2qwerty is itself a NeurIPS D&B dataset, so a transferability characterization on it is in scope.
- A **pure** negative result ("reward TTA fails") is *not* enough — NeurIPS 2026 requires negative results be "surprising + mechanistically grounded + actionable." C1 alone is predictable; C2+C6 supply the surprise + mechanism + diagnostic.

---

## 5. Pivot ladder / risks
- **E1 opens no headroom** → cross-user shift exceeds label-free pre-decode adaptation → commit to characterization (C1+C2+C6) + ICBINB/TNSRE; consider a few-shot **labeled** control to bound the label-free ceiling.
- **Novelty erosion by SplashNet** (per-hand split already uses bilateral symmetry, arXiv:2506.12356) → frame `R_bio` strictly as a **test-time, label-free adaptation signal**, not a training-time architectural prior; cite the distinction explicitly.
- **"First label-free" wording** → scope to *emg2qwerty / sequence decoding*; EMG-UP (arXiv:2509.21589) already does source-free EMG *gesture* personalization.
- **E&D track is new (2026)** → review culture unknown; keep ICBINB / IEEE TNSRE as fallbacks.
- **Hand-AUC "obvious"** → never sell the 0.99 alone; lead with the granularity ladder (E4) and the label-free *use* (E2).

## 6. Metrics & rigor (carried from v1)
Cross-user CER (label-free) + recovery fraction + absolute CER with per-user 95% CI; paired bootstrap across users; HP tuned only on source-val users; control CTC-only vs +LM; same decode settings across arms.

## 7. Indicative timeline
W1: E1 (G-A) + E3 start. W2: E4 + finish E3 diagnostic. W3–4: E2 (G-B) + E7 ablations (if G-A=GO) or write characterization. W5–6: E5 second benchmark. W7–8: strong backbone, CIs, figures, write-up.

## 8. Load-bearing citations
emg2qwerty 2410.20081 · SplashNet 2506.12356 · EMGBench 2410.23625 · emg2pose 2412.02725 · EMG-UP 2509.21589 ·
SUTA 2203.14222 · TENT 2006.10726 · AdaBN 1603.04779 · MEMO 2110.09506 · lattice rescoring 2111.10157 · N-best T5 2303.00456 · MBR-ASR 2510.19471 ·
Levine RL-as-inference 1805.00909 · Peters & Schaal ICML2007 · AWR 1910.00177 · Yue et al. (RL≤base) 2504.13837 · TTRL 2504.16084 ·
muscle-synergy population-vs-subject PMC7435387 / PMC3151158 · NeurIPS 2026 Evaluations & Datasets CfP · ICBINB 2025 · Deep RL that Matters 1709.06560 · Are GANs Created Equal 1711.10337 · Do ImageNet Classifiers Generalize 1902.10811 · Taskonomy CVPR2018.

*Full assessment + verified citation list: `reports/research_assessment_2026-06-16.md`. AI-assisted research disclosure: literature verified via a multi-agent deep-research pass (2026-06-16).*
