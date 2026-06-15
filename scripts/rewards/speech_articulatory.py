"""R_speech_bio — facial-sEMG-speech biosignal reward (SECONDARY, closed-set scope only).

Plan F5 / §2: facial-speech EMG open-content decoding is blocked by a data-quantity wall (this project
measured unseen-sentence ~100% WER). Use this reward ONLY in the closed-set cross-subject result and
state the scope explicitly. Components mirror qwerty_hand_timing but for articulation:

  R_duration : G2P(text) -> phoneme durations vs source per-phoneme duration priors.
  R_artic    : agreement between the broad articulatory-class sequence implied by text and source-trained
               EMG articulatory-class evidence heads (vowel/consonant, nasal/fricative/plosive, place).

Both rely on SOURCE-trained heads -> subject to the same cross-user transfer caveat as R_hand (test first).
Model/G2P hooks are injected; this is a skeleton with the contract fixed.
"""
from __future__ import annotations
from typing import Callable, Dict, List, Tuple
import torch


class SpeechArticulatoryReward:
    name = "R_bio"

    def __init__(
        self,
        g2p: Callable[[str], List[str]],                         # text -> phoneme list
        align_fn: Callable[[object, str], List[Tuple[int, str]]],  # (x, text) -> [(frame, phoneme)]
        duration_prior: Dict[str, float],                        # mu_src[phoneme] frames
        artic_evidence_fn: Callable[[object], torch.Tensor],     # x -> [T, C] broad-class evidence, source-trained
        phoneme_to_class: Callable[[str], int],                  # phoneme -> articulatory class index
        artic_weight: float = 1.0,
    ):
        self.g2p, self.align_fn = g2p, align_fn
        self.dur, self.evid = duration_prior, artic_evidence_fn
        self.p2c, self.w = phoneme_to_class, artic_weight

    def _r_duration(self, x, text) -> float:
        align = self.align_fn(x, text)
        if len(align) < 2:
            return 0.0
        # durations per phoneme run
        runs, cur, t0 = [], None, None
        for t, ph in align:
            if ph != cur:
                if cur is not None:
                    runs.append((cur, t - t0))
                cur, t0 = ph, t
        if cur is not None:
            runs.append((cur, align[-1][0] - t0 + 1))
        pen = sum(abs(d - self.dur.get(ph, d)) for ph, d in runs)
        return -pen / max(1, len(runs))

    def _r_artic(self, x, text) -> float:
        ev = self.evid(x)                       # [T, C]
        align = self.align_fn(x, text)
        if not align:
            return 0.0
        ll = 0.0
        for t, ph in align:
            if t < ev.shape[0]:
                ll += torch.log(ev[t, self.p2c(ph)].clamp_min(1e-6)).item()
        return ll / max(1, len(align))

    def score(self, x, hyps: List[str]) -> torch.Tensor:
        return torch.tensor(
            [self._r_duration(x, h) + self.w * self._r_artic(x, h) for h in hyps],
            dtype=torch.float32,
        )
