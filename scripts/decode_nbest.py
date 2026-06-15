"""N-best decoding + caching (Step 1 infra). Cache once, develop rewards without re-decoding.

Cache schema (one file per trial): <cache_dir>/<subject_id>/<trial_id>.nbest.json
{
  "trial_id": "...", "subject_id": "...",
  "reference": "the ground-truth transcript",          # labels used ONLY for eval, never adaptation
  "hypotheses": [
    {"text": "...", "ctc_logprob": -123.4, "lm_logprob": -56.7,
     "alignment": [[frame_t, "char"], ...], "timestamps": []}
  ]
}

MODEL HOOK: implement `decode_nbest(model, x, lm, beam, n)` for the emg2qwerty backbone (TDS/SplashNet);
everything downstream (oracle gate, rewards, adaptation) consumes this cache and is model-agnostic.
"""
from __future__ import annotations
import json, os
from typing import Any, Dict, List


def write_nbest(cache_dir: str, subject_id: str, trial_id: str, reference: str,
                hypotheses: List[Dict[str, Any]]) -> str:
    d = os.path.join(cache_dir, subject_id)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{trial_id}.nbest.json")
    json.dump({"trial_id": trial_id, "subject_id": subject_id,
               "reference": reference, "hypotheses": hypotheses}, open(path, "w"))
    return path


def decode_nbest(model, x, lm, beam: int = 100, n: int = 100) -> List[Dict[str, Any]]:
    """TODO: emg2qwerty beam search with the char KenLM, returning top-`n` hypotheses with
    ctc/lm logprobs, CTC alignment (for R_hand/R_time), and frame timestamps.

    Reference: emg2qwerty repo uses pyctcdecode + a 6-gram char KenLM with Backspace handling.
    Keep `beam` >= `n`. Persist via write_nbest(). Phase 0.5 (oracle_nbest_cer.py) then reads the cache.
    """
    raise NotImplementedError("Wire to the emg2qwerty backbone beam decoder (TDS / SplashNet).")
