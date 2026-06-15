"""LM-reranked pseudo-label self-training — THE "RL in disguise" baseline (must be beaten).
Take the LM-reranked top-1 (optionally confidence-filtered) as a hard pseudo-label and supervised-
finetune the adapter on the target user's unlabeled stream. Contrast vs reward-posterior's SOFT q_R.
"""
from __future__ import annotations
from typing import Dict, List, Optional
from lm_rescore import rescore  # noqa
def pseudo_label(hypotheses: List[Dict], conf_threshold: Optional[float] = None) -> Optional[str]:
    if not hypotheses: return None
    top = rescore(hypotheses)
    if conf_threshold is not None:
        # confidence-filtered variant: skip low-margin trials
        scores = sorted((h["ctc_logprob"] for h in hypotheses), reverse=True)
        if len(scores) > 1 and (scores[0] - scores[1]) < conf_threshold: return None
    return top
# TODO: supervised CTC finetune of the adapter on (x, pseudo_label) pairs.
