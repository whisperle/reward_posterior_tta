# Updated Research Plan: Reward-Calibrated Test-Time Adaptation for Cross-Subject EMG Sequence Decoding

**Working title:** Reward-Calibrated Test-Time Adaptation for Cross-Subject Biosignal Sequence Decoding  
**Primary venue target:** NeurIPS / ICLR / ICML main track  
**Fallback venues:** Interspeech / ICASSP / NeurIPS Datasets & Benchmarks / workshop  
**Main benchmark:** emg2qwerty wrist sEMG text decoding  
**Second benchmark:** newly collected facial sEMG speech  
**Optional third benchmark:** EMGBench / another public EMG OOD benchmark  

---

## 1. Core Thesis

The paper should not be framed as simply **“RL for EMG”**. That framing is too weak and too vulnerable to being dismissed as an application of existing test-time RL or self-training ideas.

The stronger framing is:

> We propose a **label-free, source-free test-time adaptation method** that personalizes biosignal sequence decoders to unseen subjects by constructing a **reward-induced target distribution** over decoded hypotheses. The reward combines language plausibility, multi-view biosignal consistency, and physiology/task-specific plausibility. The method adapts only a small subject-specific module or normalization parameters, avoiding unstable full-model sequence-level RL.

In short:

> **Reward-posterior test-time adaptation for cross-subject biosignal sequence decoding.**

The optimization may use MBR, MWER, policy-gradient, or KL-based distillation, but the paper contribution should be the **reward-posterior adaptation framework** and the **biosignal-specific reward family**, not the RL algorithm itself.

---

## 2. Task Hierarchy

| Priority | Task | Role in the Paper | Decision |
|---|---|---|---|
| **Main task** | **emg2qwerty wrist sEMG typing** | Main public benchmark; main quantitative claim; main method validation | Mandatory |
| **Second task** | **facial sEMG speech** | Cross-modality generalization: wrist typing → facial speech EMG | Mandatory for top-venue submission |
| **Optional third task** | **EMGBench / public EMG OOD task** | Shows method is not text-only or LM-only | Add only after emg2qwerty gate passes |

### Why emg2qwerty should be the main task

emg2qwerty is the strongest main benchmark because it is public, large-scale, sequence-based, and explicitly cross-user. It also has the exact structure needed for the method:

- cross-subject domain shift;
- no-label target-user adaptation setting;
- sequence decoding;
- language prior;
- bilateral wristbands;
- QWERTY hand assignment;
- timing/typing dynamics.

This makes it the best battlefield for showing that the method is not just a heuristic but a serious cross-subject adaptation method.

### Why facial sEMG speech should be the second task

The newly collected facial sEMG speech data should be used to prove generalization, not as the sole main benchmark.

It answers the key reviewer concern:

> Is the method merely exploiting QWERTY-specific structure, or is it a general reward-based adaptation framework for biosignal sequence decoding?

The facial sEMG speech task should therefore be presented as a second-domain validation:

- different sensor placement;
- different physiology;
- different output structure;
- same label-free cross-subject adaptation framework.

### Why the optional third task helps

A public non-text EMG benchmark such as EMGBench would help address another possible critique:

> Is the method just an LM-powered text decoder?

On a non-text EMG task, the method must work without `R_lm`, relying instead on multi-view consistency and biosignal/temporal plausibility.

---

## 3. Method: Reward-Posterior Test-Time Adaptation

### 3.1 Problem setup

Given:

- a source-trained biosignal sequence decoder `p_{θ0}(y | x)`;
- a new unseen subject;
- an unlabeled target-subject EMG stream `{x_i}`;
- no target-subject labels during adaptation.

Goal:

> Adapt the model to the new subject using only unlabeled EMG, while improving sequence decoding accuracy on held-out target-subject data.

The target labels are used only for evaluation.

---

### 3.2 Reward-induced target distribution

For each EMG input `x`, decode an N-best set of candidate sequences:

```text
Y_N(x) = {y_1, y_2, ..., y_N}
```

Score each candidate with a composite reward:

```text
R(y, x) = α R_lm(y) + β R_sc(y, x) + γ R_bio(y, x)
```

Then construct a reward-posterior distribution:

```text
q_R(y | x) ∝ p_{θ0}(y | x) exp(τ R(y, x))
```

where:

- `p_{θ0}(y | x)` is the frozen source model probability;
- `R(y, x)` is the composite reward;
- `τ` controls reward sharpness;
- `q_R(y | x)` is a soft target distribution over hypotheses.

This turns the reward into a distributional pseudo-target rather than a single hard pseudo-label.

---

### 3.3 Adaptation objective

Adapt a small parameter set `φ`, not the full model:

- normalization affine parameters;
- subject-specific bottleneck adapter;
- low-rank adapter;
- small calibration layer.

The objective:

```text
min_φ  KL(q_R(y | x) || p_{θ0+φ}(y | x))
     + λ KL(p_{θ0+φ}(y | x) || p_{θ0}(y | x))
```

Interpretation:

1. The first term distills the reward-posterior into the adapted model.
2. The second term prevents collapse or over-adaptation.
3. Updating only small modules keeps adaptation stable.

This is safer and more reviewer-friendly than directly applying full-model REINFORCE.

---

## 4. Reward Design

The core contribution is the reward family, especially the biosignal-specific terms.

```text
R(y, x) = α R_lm(y) + β R_sc(y, x) + γ R_bio(y, x)
```

### 4.1 Language reward: `R_lm`

Purpose:

> Is the decoded sequence plausible English?

Possible implementation:

- character-level LM;
- word-level LM;
- benchmark-provided KenLM;
- fixed external LM.

Important caveat:

> `R_lm` alone is not the novelty.

`R_lm` alone is close to LM reranking or LM-reranked pseudo-label self-training. It must be treated as a baseline component, not the main contribution.

---

### 4.2 Multi-view self-consistency reward: `R_sc`

Purpose:

> Does the decoded sequence remain stable under content-preserving EMG augmentations?

Possible augmentations:

- channel dropout;
- gain jitter;
- small time warp;
- temporal shift;
- band masking;
- mild frequency perturbation;
- sensor-noise perturbation.

Possible reward form:

```text
R_sc(y, x) = mean_k log p_{θ0}(y | a_k(x))
```

where `a_k(x)` is an augmented view of the EMG input.

Alternative reward:

```text
R_sc(y, x) = - mean_k EditDistance(y, Decode(a_k(x)))
```

This is biosignal-specific because stable neural/muscle content should survive plausible sensor perturbations.

---

### 4.3 emg2qwerty biosignal reward: `R_bio`

For emg2qwerty, `R_bio` should exploit bilateral wristbands and QWERTY structure.

Possible components:

#### Hand-assignment consistency

Map a candidate transcript `y` to a sequence of QWERTY keys, then to left/right hand assignments.

Reward agreement between:

- the hand assignment implied by the candidate text;
- the left/right hand evidence in the bilateral wrist EMG.

Possible form:

```text
R_hand(y, x) = - CE(h_y(t), h_hat_x(t))
```

where:

- `h_y(t)` is the hand sequence implied by the candidate transcript and CTC alignment;
- `h_hat_x(t)` is a source-trained hand-evidence signal from EMG.

#### Timing plausibility

Reward plausible inter-key intervals and typing dynamics:

```text
R_time(y, x) = - Σ_i | Δt_i(y, x) - μ_src(c_i, c_{i+1}) |
```

where:

- `Δt_i(y, x)` is the inferred time between candidate keystrokes;
- `μ_src(c_i, c_{i+1})` is the source-domain timing prior for character transitions.

Final emg2qwerty biosignal reward:

```text
R_bio = R_hand + R_time
```

---

### 4.4 Facial sEMG speech biosignal reward

For facial sEMG speech, replace the QWERTY hand/timing prior with speech-specific biosignal plausibility.

```text
R(y, x) = α R_lm(y) + β R_sc(y, x) + γ R_speech_bio(y, x)
```

Possible `R_speech_bio` components:

#### Phoneme duration plausibility

Convert candidate transcript `y` to phonemes using G2P, then reward plausible phoneme durations under the model alignment.

```text
R_duration(y, x) = - Σ_j | d_j(y, x) - μ_src(phone_j) |
```

#### Articulatory smoothness

Penalize implausible rapid transitions in articulatory features:

- place of articulation;
- manner of articulation;
- voicing;
- vowel/consonant transitions;
- nasal/fricative/plosive transitions.

#### Channel-group consistency

If channels are placed around facial/neck/jaw muscles, train source-domain auxiliary evidence heads for broad articulatory classes:

- vowel vs consonant;
- bilabial;
- alveolar;
- velar;
- nasal;
- fricative;
- plosive.

Reward candidate transcripts whose induced phoneme/articulatory sequence agrees with the EMG-derived evidence.

---

## 5. Main emg2qwerty Experimental Plan

### Phase 0: Reproduce anchors

Reproduce or obtain:

| Anchor | Purpose |
|---|---|
| Generic cross-user baseline | Main zero-shot floor |
| LM-rescored baseline | Decode-time LM baseline |
| Labeled personalization | Supervised skyline |
| Strong backbone baseline, e.g. SplashNet-like | Avoid stale comparison |

Report:

- CER;
- WER;
- per-user CER;
- recovery fraction;
- paired bootstrap confidence intervals.

---

### Phase 1: Decisive gate

Before expanding to multiple tasks, run a strict bake-off on emg2qwerty.

| Arm | Purpose |
|---|---|
| No adaptation | Basic floor |
| LM rescoring only | Checks whether improvement is decoding-only |
| LM pseudo-label self-training | Main “RL in disguise” baseline |
| Confidence-filtered pseudo-label self-training | Stronger self-training baseline |
| TENT / entropy minimization | Cheap generic TTA baseline |
| AdaBN / norm-stat adaptation | Cheap signal-shift baseline |
| Euclidean / subspace alignment | EMG cross-subject baseline |
| Reward-posterior TTA | Proposed method |
| Labeled personalization | Upper skyline |

### Go/no-go criteria

Continue only if the proposed method:

1. beats LM rescoring;
2. beats LM pseudo-label self-training;
3. beats TENT/AdaBN or another strong cheap TTA baseline;
4. recovers at least 25% of the zero-shot-to-personalized gap;
5. shows a clear contribution from `R_sc` and/or `R_bio` beyond `R_lm`.

Recovery fraction:

```text
Recovery = (CER_zero_shot - CER_method)
         / (CER_zero_shot - CER_labeled_personalized)
```

Survival threshold:

```text
Recovery > 25%
```

Strong main-track threshold:

```text
Recovery ≈ 35% or higher
```

---

## 6. Required Ablations

The ablation table should answer:

> Does the biosignal reward add real information beyond LM pseudo-labeling?

| Ablation | Question Answered |
|---|---|
| `R_lm` only | Is the method just LM pseudo-labeling? |
| `R_sc` only | Does EMG multi-view consistency help by itself? |
| `R_bio` only | Does physiology/task plausibility help by itself? |
| `R_lm + R_sc` | Does self-consistency add value beyond LM? |
| `R_lm + R_bio` | Does biosignal structure add value beyond LM? |
| Full reward | Main result |
| Hard pseudo-label update | Is soft reward-posterior better than self-training? |
| Soft reward-posterior update | Proposed distributional method |
| Full-model update | Is full adaptation unstable? |
| Adapter/norm-only update | Preferred stable method |

Desired result pattern:

```text
R_lm only ≈ LM self-training
R_lm + R_sc > R_lm only
R_lm + R_sc + R_bio > R_lm + R_sc
Full method > TENT/AdaBN/self-training
```

If this pattern does not appear, the top-venue method claim becomes weak.

---

## 7. Facial sEMG Speech Transfer Plan

### 7.1 Role

Facial sEMG speech is the second-domain validation.

It should show that the method is not limited to:

- wrist EMG;
- QWERTY typing;
- bilateral hand structure;
- emg2qwerty-specific timing priors.

---

### 7.2 Protocol

Use a strict label-free cross-subject protocol:

1. Train a generic model on source subjects.
2. Hold out one or more target subjects.
3. Adapt using only unlabeled target-subject EMG.
4. Evaluate on held-out target-subject trials.
5. Use target labels only for final evaluation.
6. Tune hyperparameters only on source-validation subjects.

Recommended evaluation:

- LOSO or held-out-subject split;
- unseen-sentence split;
- chronological simulated-online adaptation;
- PER, CER, WER;
- per-subject variance;
- adaptation-data efficiency curve.

---

### 7.3 Avoid the closed-set trap

Do not let the task become recognition among a fixed set of repeated sentences.

Required safeguards:

- separate adaptation utterances and evaluation utterances;
- include unseen-sentence evaluation;
- avoid training the LM on evaluation transcripts;
- report open-vocabulary or at least unseen-prompt decoding metrics;
- report PER/CER/WER, not only classification accuracy.

---

## 8. Optional Third Task

Add a public EMG OOD benchmark only after the emg2qwerty gate passes.

Purpose:

> Show that the method works even when there is no language model.

Possible setting:

```text
R(y, x) = β R_sc(y, x) + γ R_bio_or_temporal(y, x)
```

This would help defend against the critique that the method is only an LM-enhanced text decoder.

Candidate benchmarks:

- EMGBench;
- emg2pose;
- other public cross-subject EMG gesture/pose benchmarks.

---

## 9. Implementation Roadmap

### Step 1: N-best cache infrastructure

Build decoding and caching first.

```text
emg2qwerty/
  decode_nbest.py
  cache/
    subject_id/
      trial_id.nbest.json
```

Each cached item:

```json
{
  "trial_id": "...",
  "subject_id": "...",
  "hypotheses": [
    {
      "text": "...",
      "ctc_logprob": -123.4,
      "lm_logprob": -56.7,
      "alignment": "...",
      "timestamps": []
    }
  ]
}
```

This lets reward development proceed without repeatedly decoding from scratch.

---

### Step 2: Baseline suite

Implement baselines before the proposed method.

```text
baselines/
  lm_rescore.py
  pseudo_label_self_train.py
  confidence_filtered_self_train.py
  tent_entropy_min.py
  adabn.py
  subspace_alignment.py
```

These are existential baselines. If the method cannot beat them, the top-venue framing is not viable.

---

### Step 3: Reward modules

```text
rewards/
  lm_reward.py
  multiview_consistency.py
  qwerty_hand_timing.py
  speech_articulatory.py
```

Each module should output normalized per-hypothesis rewards:

```json
{
  "R_lm": 0.0,
  "R_sc": 0.0,
  "R_bio": 0.0,
  "R_total": 0.0
}
```

Normalize rewards per subject or per adaptation batch to avoid scale domination.

---

### Step 4: Reward-posterior adapter update

```text
adapt/
  reward_posterior.py
  adapter_modules.py
  kl_regularization.py
  simulated_online.py
```

Update only:

- normalization affine parameters;
- small bottleneck adapters;
- low-rank adapter layers;
- calibration layers.

Avoid full-model updates in the first version.

---

### Step 5: Evaluation code

```text
eval/
  cer_wer.py
  recovery_fraction.py
  paired_bootstrap.py
  per_subject_plots.py
  reward_ablation_tables.py
```

Core plots:

1. CER by method.
2. Recovery fraction by method.
3. Per-subject CER improvement.
4. CER vs minutes of unlabeled adaptation data.
5. Reward ablation waterfall.
6. Failure cases where reward improves LM score but worsens CER.

---

## 10. Paper Structure

### Abstract

Label-free personalization for biosignal sequence decoders using reward-posterior test-time adaptation.

### 1. Introduction

- Cross-subject biosignal decoders fail without personalization.
- Labeled personalization is expensive.
- Generic test-time adaptation is often too weak.
- LM-only reward adaptation reduces to pseudo-label self-training.
- Biosignal-specific rewards can supply missing supervision.

### 2. Related Work

- EMG sequence decoding;
- cross-subject EMG adaptation;
- test-time adaptation;
- reward-based learning / MBR / MWER;
- self-training and pseudo-labeling;
- LM-guided ASR adaptation.

### 3. Problem Formulation

- Source-trained decoder;
- unseen target subject;
- unlabeled target stream;
- no target labels during adaptation.

### 4. Method

- N-best decoding;
- composite reward;
- reward-posterior construction;
- KL-constrained adapter update;
- simulated-online adaptation.

### 5. emg2qwerty Experiments

- Benchmark protocol;
- baselines;
- main results;
- recovery fraction;
- per-subject analysis.

### 6. Ablations

- reward components;
- hard vs soft pseudo-labels;
- adapter vs full-model update;
- amount of unlabeled adaptation data.

### 7. Facial sEMG Speech Transfer

- data collection;
- protocol;
- reward adaptation;
- results;
- cross-domain analysis.

### 8. Optional Public EMG OOD Benchmark

- non-text setting;
- no LM reward;
- generality evidence.

### 9. Limitations

- no real online user study;
- method may still underperform labeled personalization;
- reward calibration is sensitive;
- LM reward may introduce text prior bias;
- biosignal reward requires task structure.

### 10. Conclusion

Reward-calibrated test-time adaptation is a viable path toward label-free personalization of biosignal sequence decoders if biosignal-specific rewards outperform LM-only self-training and simple TTA baselines.

---

## 11. What to Avoid

Do not claim:

```text
We introduce RL for EMG.
```

Instead claim:

```text
We introduce a reward-posterior test-time adaptation framework for label-free cross-subject biosignal sequence decoding.
```

Do not rely on:

- `R_lm` only;
- old weak baselines only;
- single private dataset only;
- full-model RL updates;
- closed-set sentence recognition;
- online deployment claims without a user study.

---

## 12. Decision Tree

### Continue toward NeurIPS / ICLR / ICML if:

- reward-posterior TTA beats LM self-training;
- it beats TENT/AdaBN or another cheap TTA baseline;
- `R_sc` and `R_bio` explain a visible part of the gain;
- results hold on a strong backbone;
- facial sEMG speech shows transfer under a strict protocol.

### Downgrade to Interspeech / ICASSP if:

- gains are real but modest;
- results are mainly single-dataset;
- method beats self-training but not all cheap TTA baselines;
- facial sEMG speech transfer is positive but underpowered.

### Pivot to a phenomenon/benchmark paper if:

- reward adaptation does not beat self-training;
- `R_sc` and `R_bio` add little;
- AdaBN/TENT explain most of the gains;
- results are unstable across subjects.

---

## 13. Immediate Action Items

### Week 1: Reproduction and infrastructure

- Set up emg2qwerty decoding.
- Reproduce generic zero-shot baseline.
- Build N-best cache.
- Implement CER/WER and recovery fraction.

### Week 2: Dangerous baselines

- LM rescoring.
- LM pseudo-label self-training.
- Confidence-filtered self-training.
- AdaBN.
- TENT / entropy minimization.

### Week 3: First method prototype

- Implement `R_lm`.
- Implement `R_sc` with EMG augmentations.
- Implement reward-posterior distribution.
- Update only adapter/norm parameters.

### Week 4: emg2qwerty decisive gate

- Run no-adapt, LM-rescore, self-training, AdaBN/TENT, and reward-posterior TTA.
- Report per-subject CER.
- Compute recovery fraction.
- Decide whether to continue.

### Week 5–6: Biosignal reward

- Implement QWERTY hand-assignment reward.
- Implement timing plausibility reward.
- Run reward ablations.
- Verify that `R_bio` adds value beyond `R_lm + R_sc`.

### Week 7–8: Facial sEMG speech transfer

- Define strict held-out-subject and unseen-sentence protocol.
- Train source-subject model.
- Adapt on unlabeled target-subject EMG.
- Evaluate PER/CER/WER.

### Later: Scaling and paper polish

- Add strong backbone.
- Add paired bootstrap confidence intervals.
- Add optional public EMG benchmark.
- Prepare paper figures and ablation tables.

---

## 14. Final Recommendation

The project is worth pursuing, but only under a strict fail-fast plan.

The correct research direction is:

> **Method-first label-free cross-subject adaptation for biosignal sequence decoding, using reward-posterior test-time adaptation and biosignal-specific reward design.**

The correct task combination is:

1. **emg2qwerty** as the main public benchmark;
2. **facial sEMG speech** as transfer/generalization evidence;
3. **optional public EMG OOD benchmark** if the first two are positive.

The key technical bet is:

> `R_sc + R_bio` must add real signal beyond `R_lm` and must beat LM pseudo-label self-training plus cheap TTA baselines.

If that bet holds, the work has a plausible top-ML-venue path. If it fails, the infrastructure can still support a strong controlled study or speech/signal-processing submission.
