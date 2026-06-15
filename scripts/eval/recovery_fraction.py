"""Recovery fraction: how much of the zero-shot -> labeled-personalized gap a method closes.

Recovery = (CER_zeroshot - CER_method) / (CER_zeroshot - CER_personalized)

IRON RULE (plan F6): always report absolute CER + CI next to recovery. 25% recovery of a 45-pt
gap is still ~40% CER (unusable) — recovery must not be read as "solved".
"""
from __future__ import annotations


def recovery_fraction(cer_zeroshot: float, cer_method: float, cer_personalized: float) -> float:
    gap = cer_zeroshot - cer_personalized
    if gap <= 0:
        return float("nan")
    return (cer_zeroshot - cer_method) / gap


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--zeroshot", type=float, required=True)
    p.add_argument("--method", type=float, required=True)
    p.add_argument("--personalized", type=float, required=True)
    a = p.parse_args()
    rf = recovery_fraction(a.zeroshot, a.method, a.personalized)
    print(f"CER zeroshot={a.zeroshot:.3f} method={a.method:.3f} personalized={a.personalized:.3f}")
    print(f"Recovery = {rf:.1%}  (survival >25%, strong >=35%) | abs CER_method={a.method:.3f}")
