"""R_bio for emg2qwerty = R_hand + R_time — the genuinely novel reward (no close prior twin).

R_hand : agreement between the left/right-hand sequence IMPLIED by a candidate transcript (via the
         QWERTY layout) and the per-frame hand EVIDENCE decoded from the bilateral wrist EMG by a
         source-trained hand head `h_hat`.  R_hand(y,x) = - CE(h_y, h_hat_x)   (higher = better)
R_time : plausibility of inferred inter-key intervals vs source-domain transition-time priors.

GATED by plan Phase 0.6: the hand head `h_hat` is source-trained and must still transfer to unseen
users to be a valid reward (test its cross-user AUC first). The QWERTY->hand map below is exact.
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional, Tuple
import torch

# Standard QWERTY touch-typing hand assignment (left='L', right='R'). Space/backspace -> neutral 'N'.
_LEFT = set("qwertasdfgzxcvb12345`")
_RIGHT = set("yuiophjklnm67890-=[]\\;',./")
def key_to_hand(ch: str) -> str:
    c = ch.lower()
    if c in _LEFT:
        return "L"
    if c in _RIGHT:
        return "R"
    return "N"  # space, backspace, punctuation handled elsewhere


def transcript_hand_sequence(text: str) -> List[str]:
    """Hand label per typed character (skip neutral)."""
    return [key_to_hand(c) for c in text if key_to_hand(c) != "N"]


class QwertyHandTimingReward:
    name = "R_bio"

    def __init__(
        self,
        hand_evidence_fn: Callable[[object], torch.Tensor],   # x -> per-frame P(hand) [T,2] (L,R), source-trained
        align_fn: Callable[[object, str], List[Tuple[int, str]]],  # (x, text) -> [(frame_t, char)] via CTC alignment
        transition_time_prior: Dict[Tuple[str, str], float],  # mu_src[(c_i,c_{i+1})] in ms
        time_weight: float = 1.0,
    ):
        self.hand_evidence_fn = hand_evidence_fn
        self.align_fn = align_fn
        self.mu = transition_time_prior
        self.time_weight = time_weight

    def _r_hand(self, x: object, text: str) -> float:
        ev = self.hand_evidence_fn(x)              # [T,2] prob(L), prob(R)
        align = self.align_fn(x, text)             # [(frame_t, char)]
        if not align:
            return 0.0
        ll = 0.0
        idx = {"L": 0, "R": 1}
        for t, ch in align:
            h = key_to_hand(ch)
            if h == "N" or t >= ev.shape[0]:
                continue
            ll += torch.log(ev[t, idx[h]].clamp_min(1e-6)).item()  # log P(evidence agrees with implied hand)
        return ll / max(1, len(align))             # = -CE up to constant

    def _r_time(self, x: object, text: str) -> float:
        align = self.align_fn(x, text)
        if len(align) < 2:
            return 0.0
        pen = 0.0
        # frame index -> ms requires the model frame rate; caller can fold it into mu. Here use frame deltas.
        for (t0, c0), (t1, c1) in zip(align, align[1:]):
            dt = t1 - t0
            mu = self.mu.get((c0.lower(), c1.lower()))
            if mu is not None:
                pen += abs(dt - mu)
        return -pen / max(1, len(align) - 1)

    def score(self, x: object, hyps: List[str]) -> torch.Tensor:
        out = []
        for h in hyps:
            out.append(self._r_hand(x, h) + self.time_weight * self._r_time(x, h))
        return torch.tensor(out, dtype=torch.float32)


if __name__ == "__main__":
    # sanity: hand map + transcript hand sequence
    assert key_to_hand("a") == "L" and key_to_hand("k") == "R" and key_to_hand(" ") == "N"
    assert transcript_hand_sequence("ak ") == ["L", "R"]
    print("qwerty hand map self-test OK")
