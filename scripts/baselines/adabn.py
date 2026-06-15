"""Adaptive BatchNorm — recompute normalization statistics on the target user's stream (no gradients).
The cheapest signal-shift adaptation; strong on biosignal cross-user shift (cf. EMG TTA 2601.04181).
"""
from __future__ import annotations
# TODO: set all BN/norm modules to train() (track running stats), forward the target user's unlabeled
# stream WITHOUT backprop to re-estimate per-user mean/var, then eval(). Returns the adapted model.
def adapt(model, unlabeled_stream): raise NotImplementedError("recompute norm stats on target stream")
