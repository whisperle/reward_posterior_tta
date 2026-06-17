"""E5 (EXPERIMENT_PLAN_v2 §2) — generality of the label-granularity transfer gap on a SECOND,
non-text EMG benchmark: NinaproDB5 (Myo, 16ch @200Hz, 10 subjects, 3 exercises / 53 gestures).
No language model anywhere — tests that the C2 phenomenon (coarse transfers cross-subject, fine
doesn't) is not an emg2qwerty/LM artifact.

Granularity ladder (cross-subject, leave-one-subject-out):
  move/rest (2)  ->  exercise (3, active windows)  ->  gesture (53)
For each granularity we report source-train acc, cross-subject (held-out) acc, and the gap. The
prediction (from E4) is that the cross-subject gap WIDENS as the label gets finer.

Method mirrors E4's probe: standard time-domain features (RMS, MAV, WL, ZC per channel = 64-d) over
200 ms windows -> small MLP -> LOSO. Self-contained; CPU is fine.
"""
from __future__ import annotations
import argparse, glob, json, os
from pathlib import Path
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

FS = 200
WIN = 40      # 200 ms
STRIDE = 20   # 100 ms
EX_BASE = {1: 0, 2: 12, 3: 29}   # global gesture-id offset per exercise (E1:1-12, E2:13-29, E3:30-52)


def _features(win):  # win: (WIN, 16) -> (64,)
    rms = np.sqrt((win ** 2).mean(0))
    mav = np.abs(win).mean(0)
    wl = np.abs(np.diff(win, axis=0)).sum(0)
    zc = (np.abs(np.diff(np.sign(win), axis=0)) > 0).sum(0)
    return np.concatenate([rms, mav, wl, zc]).astype(np.float32)


def _load_subject(sdir):
    X, g_gesture, g_ex, g_move = [], [], [], []
    for f in sorted(glob.glob(os.path.join(sdir, "*_E*_*.mat"))):
        ex = int(Path(f).stem.split("_E")[1][0])   # exercise 1/2/3 from filename
        m = sio.loadmat(f)
        emg = m["emg"].astype(np.float32); restim = m["restimulus"].ravel().astype(int)
        for s in range(0, len(emg) - WIN, STRIDE):
            w = emg[s:s + WIN]
            lab = np.bincount(restim[s:s + WIN]).argmax()   # majority restimulus
            X.append(_features(w))
            move = int(lab > 0)
            g_move.append(move)
            g_ex.append(ex if move else 0)                  # 0=rest, else exercise group
            g_gesture.append(EX_BASE[ex] + lab if move else 0)
    return (np.stack(X), np.array(g_gesture), np.array(g_ex), np.array(g_move))


def _train_eval(Xtr, ytr, Xte, yte, n_classes, device, active_tr=None, active_te=None, epochs=12):
    """Train MLP on (Xtr,ytr); return (train_acc, test_acc). If active masks given, restrict BOTH
    train and eval to active (non-rest) windows (for exercise/gesture granularities)."""
    if active_tr is not None:
        Xtr, ytr = Xtr[active_tr], ytr[active_tr]; Xte, yte = Xte[active_te], yte[active_te]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Linear(128, n_classes)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
    xt = torch.tensor(Xtr, device=device); yt = torch.tensor(ytr, device=device).long()
    bs = 4096
    for _ in range(epochs):
        perm = torch.randperm(len(yt), device=device)
        for i in range(0, len(yt), bs):
            idx = perm[i:i + bs]; opt.zero_grad()
            loss = lossf(net(xt[idx]), yt[idx]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        tr = (net(xt).argmax(-1) == yt).float().mean().item()
        xe = torch.tensor(Xte, device=device); ye = torch.tensor(yte, device=device).long()
        te = (net(xe).argmax(-1) == ye).float().mean().item()
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/scratch/cl6707/datasets/ninapro_db5")
    ap.add_argument("--out", default="/scratch/cl6707/datasets/ninapro_db5/e5_results")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--folds", type=int, default=10, help="number of LOSO folds (subjects)")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    subs = sorted(glob.glob(os.path.join(args.data_root, "s*")))
    subs = [s for s in subs if os.path.isdir(s)][: args.folds]
    print(f"subjects: {[Path(s).name for s in subs]}", flush=True)
    data = {Path(s).name: _load_subject(s) for s in subs}
    for k, v in data.items():
        print(f"  {k}: windows={len(v[0])} gestures={len(np.unique(v[1]))}", flush=True)

    grans = {"move(2)": (3, "move"), "exercise(3,active)": (1, "ex_active"), "gesture(53)": (1, "gesture")}
    # mapping: index into tuple (X=0,gesture=1,ex=2,move=3)
    results = {g: {"train": [], "cross": []} for g in grans}
    names = list(data.keys())
    for held in names:
        tr_names = [n for n in names if n != held]
        Xtr = np.concatenate([data[n][0] for n in tr_names]); Xte = data[held][0]
        for g in grans:
            if g == "move(2)":
                ytr = np.concatenate([data[n][3] for n in tr_names]); yte = data[held][3]
                tra, cra = _train_eval(Xtr, ytr, Xte, yte, 2, device)
            elif g.startswith("exercise"):
                ytr = np.concatenate([data[n][2] for n in tr_names]); yte = data[held][2]
                atr = ytr > 0; ate = yte > 0
                tra, cra = _train_eval(Xtr, ytr, Xte, yte, 4, device, atr, ate)
            else:
                ytr = np.concatenate([data[n][1] for n in tr_names]); yte = data[held][1]
                atr = ytr > 0; ate = yte > 0
                tra, cra = _train_eval(Xtr, ytr, Xte, yte, 53, device, atr, ate)
            results[g]["train"].append(tra); results[g]["cross"].append(cra)
        print(f"held={held} done", flush=True)

    summary = {}
    print("\n=== E5 NinaproDB5 cross-subject granularity ladder (LOSO mean) ===")
    print(f"{'granularity':20s} {'chance':>7s} {'src_train':>9s} {'crosssubj':>9s} {'gap':>7s}")
    chance = {"move(2)": 0.5, "exercise(3,active)": 1/3, "gesture(53)": 1/52}
    for g in grans:
        tr = float(np.mean(results[g]["train"])); cr = float(np.mean(results[g]["cross"]))
        summary[g] = {"chance": round(chance[g], 4), "src_train": round(tr, 4),
                      "crosssubj": round(cr, 4), "gap": round(tr - cr, 4),
                      "cross_per_fold": [round(x, 4) for x in results[g]["cross"]]}
        print(f"{g:20s} {chance[g]:7.3f} {tr:9.3f} {cr:9.3f} {tr-cr:7.3f}")
    os.makedirs(args.out, exist_ok=True)
    json.dump(summary, open(os.path.join(args.out, "ladder.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
