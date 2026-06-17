"""N-best decoding + caching (Step 1 infra). Cache once, develop rewards without re-decoding.

Cache schema (one file per trial): <cache_dir>/<subject_id>/<trial_id>.nbest.json
{
  "trial_id": "...", "subject_id": "...",
  "reference": "the ground-truth transcript",          # labels used ONLY for eval, never adaptation
  "hypotheses": [
    {"text": "...", "model_logprob": -123.4, "lm_logprob": -56.7,
     "alignment": [[frame_t, "char"], ...], "timestamps": []}
  ]
}

MODEL HOOK (now wired): `NBestCTCBeamDecoder` extends emg2qwerty's `CTCBeamDecoder` to expose the
full sorted beam (the N-best) after decoding a session's emissions. The plumbing that loads the
frozen generic checkpoint and feeds a held-out user's test sessions lives in
`scripts/phase0/run_nbest_cache.py`. Everything downstream (oracle gate, rewards, adaptation)
consumes this cache and is model-agnostic.
"""
from __future__ import annotations
import json, os
from typing import Any, Dict, List, Optional

import numpy as np


def write_nbest(cache_dir: str, subject_id: str, trial_id: str, reference: str,
                hypotheses: List[Dict[str, Any]]) -> str:
    d = os.path.join(cache_dir, subject_id)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{trial_id}.nbest.json")
    json.dump({"trial_id": trial_id, "subject_id": subject_id,
               "reference": reference, "hypotheses": hypotheses}, open(path, "w"))
    return path


# ---------------------------------------------------------------------------
# N-best decoder: emg2qwerty's CTCBeamDecoder keeps a beam sorted by p_total and
# already exposes the top-1 via decode()/finish(). We subclass it to read the
# full sorted beam (the N-best set) plus per-hypothesis scores and alignments.
# Import is deferred so that the cache-consuming tools (oracle gate, rewards)
# don't require kenlm/emg2qwerty to be installed.
# ---------------------------------------------------------------------------
def _make_nbest_decoder_cls():
    from emg2qwerty.decoder import CTCBeamDecoder
    from emg2qwerty.charset import charset

    class NBestCTCBeamDecoder(CTCBeamDecoder):
        """CTCBeamDecoder that returns the full sorted beam as an N-best list."""

        def nbest(self, emissions: np.ndarray, timestamps: Optional[np.ndarray] = None,
                  n: int = 100) -> List[Dict[str, Any]]:
            """Decode one session's emissions (T, num_classes) and return up to `n`
            hypotheses, highest model score first.

            Per hypothesis:
              - text:          decoded transcript (delete keys collapsed to text via charset)
              - model_logprob: beam total log-prob p_total (acoustic + weighted LM + insertion)
              - lm_logprob:    sum of raw (unweighted) per-token KenLM scores along the path
              - alignment:     [[onset_timestamp, char], ...] for R_hand / R_time
              - timestamps:    onset timestamps per decoded label
            NOTE keep `beam_size >= n` so the N-best isn't truncated below the requested depth.
            """
            cs = self._charset
            if timestamps is None:
                timestamps = np.arange(len(emissions))
            self.reset()
            self.decode(emissions=emissions, timestamps=timestamps, finish=True)

            out: List[Dict[str, Any]] = []
            for b in self.beam[:n]:
                labels = b.decoding
                text = cs.labels_to_str(labels)
                try:
                    lm_logprob = float(sum(b.lm_scores)) if b.lm_node is not None else 0.0
                except Exception:
                    lm_logprob = 0.0
                onsets = list(b.timestamps)
                alignment = [[int(t) if np.isscalar(t) else t, cs.label_to_char(l)]
                             for l, t in zip(labels, onsets)]
                out.append({
                    "text": text,
                    "model_logprob": float(b.p_total),
                    "lm_logprob": lm_logprob,
                    "alignment": alignment,
                    "timestamps": [int(t) if np.isscalar(t) else t for t in onsets],
                })
            return out

    return NBestCTCBeamDecoder


def build_nbest_decoder(lm_path: Optional[str], beam_size: int = 200,
                        max_labels_per_timestep: int = 10, lm_weight: float = 2.0,
                        insertion_bonus: float = 2.0, delete_key: str = "Key.backspace"):
    """Construct an NBestCTCBeamDecoder. `lm_path` -> models/lm/wikitext-103-6gram-charlm.bin.
    beam_size should be >= the largest N you intend to evaluate in the oracle gate."""
    cls = _make_nbest_decoder_cls()
    return cls(beam_size=beam_size, max_labels_per_timestep=max_labels_per_timestep,
               lm_path=lm_path, lm_weight=lm_weight, insertion_bonus=insertion_bonus,
               delete_key=delete_key)


def decode_nbest(decoder, emissions: np.ndarray, n: int = 100,
                 timestamps: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
    """Thin functional wrapper: `decoder` is an NBestCTCBeamDecoder (see build_nbest_decoder),
    `emissions` is a (T, num_classes) log-prob matrix for ONE session. Returns the N-best list."""
    return decoder.nbest(emissions, timestamps=timestamps, n=n)
