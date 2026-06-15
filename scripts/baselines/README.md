# Baseline suite (existential — the method must beat these)

These are the arms of the Phase-1 decisive bake-off (EXPERIMENT_PLAN §4). If reward-posterior TTA does
not beat **LM self-training** and the **best cheap TTA (MEMO/TENT/AdaBN)**, the top-venue framing is dead
(pivot to §6). Each script takes the frozen generic model + a held-out user's unlabeled stream and
returns an adapted model (or adapted decode), evaluated by `eval/` on held-out trials. Implement against
the emg2qwerty backbone; the interfaces are intentionally thin.

| File | Baseline | One-line |
|---|---|---|
| `lm_rescore.py` | LM rescoring, no weight update | decode-time char-LM rerank of the N-best; the floor the reward must beat |
| `self_training.py` | LM-reranked pseudo-label self-training | the "RL in disguise" baseline; + a confidence-filtered variant |
| `tent.py` | TENT (entropy minimization) | adapt norm affine by minimizing prediction entropy on the target stream |
| `adabn.py` | Adaptive BatchNorm | recompute BN/norm statistics on the target user's stream (no gradient) |
| `memo.py` | **MEMO** (augmentation consistency) | the baseline that most directly threatens R_sc — minimize marginal entropy over augmented views |

Common contract:
```python
def adapt(model, unlabeled_stream, lm=None, **hp) -> adapted_model_or_decode_fn
# HP tuned ONLY on source-validation users (TTA-pitfalls discipline).
```
Euclidean/subspace alignment (EMG cross-subject UDA) is the sixth arm — implement as a preprocessing
whitening fit on the target stream (no labels).
