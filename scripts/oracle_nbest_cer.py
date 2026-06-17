"""Phase 0.5 (plan F1) — the decisive cheap gate: oracle N-best CER per held-out user.

The reward-posterior can only RE-WEIGHT hypotheses already in the N-best set. If the best
hypothesis in the set is still ~40% CER, no reward can recover the user -> the project is near
dead before the Week-4 bake-off. Run this FIRST.

Reads the N-best cache (schema in decode_nbest.py): one JSONL per (subject) or a dir of
<subject>/<trial>.nbest.json, each with {"reference": str, "hypotheses": [{"text": str, ...}]}.

GATE:  oracle N-best CER <= ~0.30  -> GO (record the N used)
       oracle N-best CER >~ 0.40   -> KILL (no headroom)  OR  increase beam/N and retry.
"""
from __future__ import annotations
import argparse, glob, json, os
from collections import defaultdict
from eval.metrics import cer  # run with PYTHONPATH=.../scripts


def _iter_items(cache_dir: str):
    for f in glob.glob(os.path.join(cache_dir, "**", "*.nbest.json"), recursive=True):
        d = json.load(open(f))
        subj = d.get("subject_id") or os.path.basename(os.path.dirname(f))
        yield subj, d["reference"], [h["text"] for h in d["hypotheses"]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", required=True, help="N-best cache root (decode_nbest.py output)")
    p.add_argument("--Ns", default="10,50,100,200", help="N-best depths to evaluate")
    p.add_argument("--go_threshold", type=float, default=0.30)
    p.add_argument("--kill_threshold", type=float, default=0.40)
    args = p.parse_args()
    Ns = [int(x) for x in args.Ns.split(",")]

    # oracle CER per (subject, N): pick the lowest-CER hypothesis in the top-N
    per_sub_oracle = defaultdict(lambda: {N: [] for N in Ns})
    top1 = defaultdict(list)
    n_trials = 0
    maxN = max(Ns)
    for subj, ref, hyps in _iter_items(args.cache_dir):
        n_trials += 1
        # Compute each hypothesis's CER ONCE, then take running-min over prefixes for each N.
        cers = [cer(ref, h) for h in hyps[:maxN]]
        if cers:
            top1[subj].append(cers[0])
        for N in Ns:
            per_sub_oracle[subj][N].append(min(cers[:N], default=1.0))

    subs = sorted(per_sub_oracle)
    print(f"trials={n_trials}  subjects={len(subs)}\n")
    print(f"{'N':>5} {'oracle_CER(macro)':>18} {'top1_CER(macro)':>16}")
    macro = lambda d: sum(sum(v) / max(1, len(v)) for v in d.values()) / max(1, len(d))
    t1 = sum(sum(v) / max(1, len(v)) for v in top1.values()) / max(1, len(top1))
    decision = None
    for N in Ns:
        oc = macro({s: per_sub_oracle[s][N] for s in subs})
        print(f"{N:>5} {oc:>18.3f} {t1:>16.3f}")
        if decision is None and oc <= args.go_threshold:
            decision = ("GO", N, oc)
    print()
    if decision:
        print(f"VERDICT: GO at N={decision[1]} (oracle CER {decision[2]:.3f} <= {args.go_threshold}). "
              f"Use this N downstream.")
    else:
        best = min((macro({s: per_sub_oracle[s][N] for s in subs}), N) for N in Ns)
        verdict = "KILL" if best[0] >= args.kill_threshold else "MARGINAL — widen beam / raise N"
        print(f"VERDICT: {verdict}. Best oracle CER {best[0]:.3f} at N={best[1]} "
              f"(> go_threshold {args.go_threshold}). Reward re-weighting has little/no headroom.")


if __name__ == "__main__":
    main()
