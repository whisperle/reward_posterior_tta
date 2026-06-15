"""Paired bootstrap CI for per-subject CER differences (method A vs B).

Resamples SUBJECTS with replacement (the unit of analysis is the user), matching emg2qwerty's
per-user evaluation. Returns the mean paired delta, its 95% CI, and the bootstrap p(delta>=0).
Use a fixed seed (no Date.now-style nondeterminism) for reproducibility.
"""
from __future__ import annotations
import argparse, json, random
from typing import Dict, List, Tuple


def paired_bootstrap(cer_a: Dict[str, float], cer_b: Dict[str, float],
                     n_boot: int = 10000, seed: int = 0) -> Tuple[float, float, float, float]:
    subs = sorted(set(cer_a) & set(cer_b))
    deltas = [cer_a[s] - cer_b[s] for s in subs]  # negative => A better (lower CER)
    rng = random.Random(seed)
    boot = []
    n = len(deltas)
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boot.append(sum(sample) / n)
    boot.sort()
    mean = sum(deltas) / n
    lo, hi = boot[int(0.025 * n_boot)], boot[int(0.975 * n_boot)]
    p_a_not_better = sum(1 for d in boot if d >= 0) / n_boot  # one-sided: A worse-or-equal
    return mean, lo, hi, p_a_not_better


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Paired bootstrap over per-subject CER (A vs B).")
    p.add_argument("--a", required=True, help="JSON {subject: CER} for method A (proposed)")
    p.add_argument("--b", required=True, help="JSON {subject: CER} for method B (baseline)")
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    a = json.load(open(args.a)); b = json.load(open(args.b))
    mean, lo, hi, p_ne = paired_bootstrap(a, b, args.n_boot, args.seed)
    print(f"mean paired delta (A-B) = {mean:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"A significantly better (lower CER) iff CI upper < 0: {'YES' if hi < 0 else 'NO'}")
    print(f"bootstrap P(A not better) = {p_ne:.4f}")
