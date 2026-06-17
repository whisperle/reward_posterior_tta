"""CER / WER metrics (uses C-accelerated python-Levenshtein when available).

Falls back to a pure-Python DP if `Levenshtein` isn't installed. The C path matters for full-session
transcripts (thousands of chars): the pure-Python O(len_ref*len_hyp) DP is ~10^4x slower and makes
the oracle N-best gate (200 hyps/session) effectively hang.
"""
from __future__ import annotations
from typing import List

try:
    from Levenshtein import distance as _c_distance  # python-Levenshtein, C-fast
except Exception:  # pragma: no cover
    _c_distance = None


def _lev(a: List[str], b: List[str]) -> int:
    """Levenshtein edit distance between two token lists (pure-Python fallback)."""
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    if _c_distance is not None:
        return _c_distance(ref, hyp) / max(1, len(ref))
    return _lev(list(ref), list(hyp)) / max(1, len(ref))


def wer(ref: str, hyp: str) -> float:
    r = ref.split()
    return _lev(r, hyp.split()) / max(1, len(r))


def corpus_cer(refs: List[str], hyps: List[str]) -> float:
    num = sum(_lev(list(r), list(h)) for r, h in zip(refs, hyps))
    den = sum(max(1, len(r)) for r in refs)
    return num / den


def corpus_wer(refs: List[str], hyps: List[str]) -> float:
    num = sum(_lev(r.split(), h.split()) for r, h in zip(refs, hyps))
    den = sum(max(1, len(r.split())) for r in refs)
    return num / den
