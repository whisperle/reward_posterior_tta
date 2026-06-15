"""CER / WER metrics (self-contained, no deps)."""
from __future__ import annotations
from typing import List


def _lev(a: List[str], b: List[str]) -> int:
    """Levenshtein edit distance between two token lists."""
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
    r = list(ref)
    return _lev(r, list(hyp)) / max(1, len(r))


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
