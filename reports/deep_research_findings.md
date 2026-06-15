# Deep-Research Findings — RL / Reward-Based Adaptation for EMG Sequence Decoding

Verified via a multi-agent deep-research pass (4 adversarial threads, 2026-06-15). Per-claim sources below; treat
quoted numbers as read from abstracts/HTML (some paywalled sources via snippets — re-verify before camera-ready).

## 1. "RL for decoding" is commodity, with small, shrinking gains
- Minimum-risk / MWER / SCST / MBR are mature (REINFORCE since 1992; MRT NMT 2016; MWER ASR 2018). Typical gains
  **4–10% relative**, occasionally ~20% under distribution shift.
- Gains **shrink as the supervised baseline/data strengthen**: MWER 7.4% (weak uni-LAS) → 4.2% (strong bi-LAS)
  [arXiv:1712.01818]; "million-hours" work shows auxiliary-objective gains wash out with data [arXiv:1904.01624].
- On large clean in-domain data, sequence-RL ≈ 0: GRPO-ASR regressed MLS 4.87→4.95; **all** its benefit was OOD
  hallucination cleanup (AMI 56%→20%) [arXiv:2509.01939]. Mechanism = exposure-bias repair, not new capability.
- RL-ASR survey (Computer Speech & Language 2024) frames these as a mature, complementary add-on with marginal,
  unstable gains. → **A paper whose claim is "RL helps decoding on dataset X" reads as incremental.**

## 2. emg2qwerty landscape (arXiv:2410.20081, NeurIPS'24 D&B)
- 32-ch wrist sEMG, 108 users / 1135 sessions / 346h, CTC + TDS-conv + 6-gram char KenLM. **Generic cross-user
  51.78% CER → personalized 6.95% CER** (~30 min labels); best user 3.16%.
- Follow-ups win via **architecture**: SplashNet (NeurIPS'25, arXiv:2506.12356) 35.7% generic / 5.5% personalized;
  transformer scaling/distillation 30.5% generic [arXiv:2507.22094]; MyoText physiology pipeline [arXiv:2601.03098].
- **RL and test-time adaptation are genuinely UNTRIED on emg2qwerty** (application white space). Authors invite
  "domain adaptation, self-supervision, end-to-end sequence learning, differentiable LMs." Motor-unit hierarchy +
  keystroke timing are named-but-unexploited structure.

## 3. Label-free / test-time adaptation prior art (the pre-emption to differentiate from)
- **arXiv:2506.11091** (June 2025): label-free ASR adaptation with an **external-LLM-likelihood reward** optimized by
  RAFT/DPO/GRPO; beats self-training ~8% rel. *This is the closest threat — our LM-reward arm is essentially this.*
- LM-reward RL ≈ **self-training on LM-reranked pseudo-labels** ("RL in disguise" critique — lethal if not beaten).
- TTA is mature: SUTA (arXiv:2203.14222), SGEM (arXiv:2306.01981), **MEMO (augmentation-consistency, Zhang 2022)**,
  DUST self-training (arXiv:2011.13439); "if your data shifts, use self-learning" (arXiv:2104.12928) — simple
  self-training is robust and hard to beat. TTA-pitfalls (Zhao et al. 2023): tuned simple baselines match fancy TTA.
- Biosignal TTA exists for **gesture** (EMGBench arXiv:2410.23625; lightweight EMG TTA arXiv:2601.04181 = AdaBN+GMM;
  EMG subspace/Euclidean alignment arXiv:2401.05386) — but **not for emg2qwerty typing**.
- TTRL (arXiv:2504.16084) is the template for "RL where labels are unavailable" as a *method* contribution.

## 4. Main-track bar + the team's RL-null prior
- "Apply method M to dataset D" is incremental unless it yields **transferable insight** (NeurIPS reviewer guidelines
  bless "novel insights from evaluating existing methods"; CVPR'26 names "main difference is the dataset" as the
  canonical incremental reject).
- The team previously found sequence-RL gave **only within-noise WER gains** on silent-speech sEMG — consistent with
  §1. Probability the literal "does RL help emg2qwerty decoding" yields a meaningful positive: **~15–20%**.
- Strongest reframing (and the basis of this project): **label-free reward-driven cross-user adaptation**, where the
  reward is *required* (no labels) — method-shaped, attacks the real 51.8% gap. Must beat self-training + cheap TTA.

## 5. The honest novelty boundary for this project
- NOT novel: the reward-posterior objective (= RWR/AWR, Peters & Schaal 2007; "RL as inference," Levine 2018);
  `R_lm` (= LM self-training); `R_sc` (≈ MEMO).
- Novel (if it works): **`R_bio`** (biosignal/physiology/task evidence rewards) + **the first label-free cross-user
  sequence-decoding result on emg2qwerty**, with EMGBench generality showing it is not an LM-only text decoder.

### Key sources
emg2qwerty 2410.20081 · SplashNet 2506.12356 · transformer-scaling 2507.22094 · MyoText 2601.03098 ·
LM-feedback ASR adaptation 2506.11091 · TTRL 2504.16084 · SUTA 2203.14222 · SGEM 2306.01981 · MEMO (Zhang 2022) ·
GRPO-ASR 2509.01939 · MWER 1712.01818 · million-hours 1904.01624 · RL-ASR survey (CSL 2024) · EMGBench 2410.23625 ·
EMG TTA 2601.04181 · EMG subspace align 2401.05386 · RWR (Peters & Schaal 2007) · RL-as-inference (Levine 2018) ·
TTA-pitfalls (Zhao et al. PMLR 2023) · NeurIPS 2025 Reviewer Guidelines.
