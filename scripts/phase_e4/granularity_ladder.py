"""E4 (EXPERIMENT_PLAN_v2 §2) — the label-granularity transfer ladder. Centerpiece of the
characterization story (proves/deepens C2).

Claim: cross-user transfer of a per-frame classifier on the FROZEN encoder's features decays
monotonically as the label gets finer: hand (2-way) >> row (~3) >> finger (~8) >> key (~30+).
The coarse end transfers near-perfectly (hand AUC 0.994, Phase 0.6); the fine end is near chance —
which is exactly why label-free sequence-decoding personalization fails cross-user (E1/E2) and why
post-hoc re-ranking has no headroom (C1).

Method (identical pipeline to Phase 0.6, only the per-frame target granularity changes): freeze the
generic model; tap penultimate features; CTC force-align the reference to label each active frame;
map that frame's character to a class at the chosen granularity; train a linear head on SOURCE users
and report per-frame accuracy / macro-F1 on HELD-OUT users vs chance (=1/num_classes).

Run inside the env on a GPU node. See sbatch/e4_granularity.sbatch.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


# ---- QWERTY granularity maps (lowercased char -> class label, or None to skip) ----
_LEFT = set("qwertasdfgzxcvb12345`")
_RIGHT = set("yuiophjklnm67890-=[]\\;',./")
_ROW_TOP = set("qwertyuiop[]\\")
_ROW_HOME = set("asdfghjkl;'")
_ROW_BOTTOM = set("zxcvbnm,./")
_ROW_NUM = set("`1234567890-=")
# standard touch-typing finger assignment (8 fingers; thumbs/space excluded)
_FINGER = {
    "lpinky": set("`1qaz"), "lring": set("2wsx"), "lmid": set("3edc"), "lindex": set("45rfvtgb"),
    "rindex": set("67yhnujm"), "rmid": set("8ik"), "rring": set("9ol"),
    "rpinky": set("0-=p;'[]\\/.,"),
}


def _hand(c):
    if c in _LEFT: return "L"
    if c in _RIGHT: return "R"
    return None


def _row(c):
    if c in _ROW_NUM: return "num"
    if c in _ROW_TOP: return "top"
    if c in _ROW_HOME: return "home"
    if c in _ROW_BOTTOM: return "bottom"
    return None


def _finger(c):
    for f, s in _FINGER.items():
        if c in s: return f
    return None


def _key(c):
    return c if (c.isalnum() or c in "`-=[]\\;',./") else None


def label_fn_factory(granularity):
    f = {"hand": _hand, "row": _row, "finger": _finger, "key": _key}[granularity]
    # build a stable class index over the map's range
    if granularity == "hand": classes = ["L", "R"]
    elif granularity == "row": classes = ["num", "top", "home", "bottom"]
    elif granularity == "finger": classes = list(_FINGER.keys())
    else: classes = sorted("abcdefghijklmnopqrstuvwxyz0123456789`-=[]\\;',./")
    idx = {c: i for i, c in enumerate(classes)}
    def fn(ch):
        k = f(ch.lower())
        return idx.get(k) if k is not None else None
    return fn, len(classes)


def _compose(root, user, data_root):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path(root, "config").resolve())):
        return compose(config_name="base", overrides=[f"user={user}", "train=False",
                                                      f"dataset.root={data_root}"])


def _feat_model(module):
    feat = nn.Sequential(*list(module.model.children())[:-2])
    for p in feat.parameters(): p.requires_grad_(False)
    return feat.eval()


def _collect(users, module, feat_model, root, data_root, split, cs, label_fn, device, limit=0):
    from hydra.utils import instantiate
    from emg2qwerty import transforms as T
    from emg2qwerty.data import WindowedEMGDataset
    import torchaudio.functional as AF
    from torch.utils.data import DataLoader
    X, Y = [], []
    for user in users:
        cfg = _compose(root, user, data_root)
        transform = T.Compose([instantiate(c) for c in cfg.transforms[split]])
        sess = [Path(data_root, f"{s['session']}.hdf5") for s in cfg.dataset[split]]
        if limit: sess = sess[:limit]
        for hp in sess:
            if not hp.exists(): continue
            ds = WindowedEMGDataset(hp, transform=transform, window_length=None, padding=(0, 0), jitter=False)
            for batch in DataLoader(ds, batch_size=1, collate_fn=WindowedEMGDataset.collate):
                tgt = batch["targets"][:, 0].to(device).long()
                if tgt.numel() == 0: continue
                with torch.no_grad():
                    emis = module.model(batch["inputs"].to(device))[:, 0]
                    feats = feat_model(batch["inputs"].to(device))[:, 0]
                Tp = emis.shape[0]
                try:
                    aligned, _ = AF.forced_align(
                        emis.cpu().unsqueeze(0), tgt.cpu().to(torch.int32).unsqueeze(0),
                        input_lengths=torch.tensor([Tp]), target_lengths=torch.tensor([tgt.numel()]),
                        blank=cs.null_class)
                    path = aligned[0].numpy()
                except Exception:
                    continue
                lab = np.full(Tp, -1, np.int64)
                for t in range(Tp):
                    l = int(path[t])
                    if l == cs.null_class: continue
                    cid = label_fn(cs.label_to_char(l))
                    if cid is not None: lab[t] = cid
                m = lab >= 0
                if m.any():
                    X.append(feats[m].cpu()); Y.append(torch.from_numpy(lab[m]))
    if not X: return torch.empty(0), torch.empty(0)
    return torch.cat(X), torch.cat(Y)


def _macro_f1(pred, y, n):
    f1s = []
    for c in range(n):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
        f1s.append(0.0 if (p + r) == 0 else 2 * p * r / (p + r))
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emg2qwerty_root", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--granularity", required=True, choices=["hand", "row", "finger", "key"])
    ap.add_argument("--source_users", nargs="+", default=["generic"])
    ap.add_argument("--heldout_users", nargs="+", default=[f"user{i}" for i in range(8)])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit_sessions", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.emg2qwerty_root).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hydra.utils import instantiate
    from emg2qwerty.charset import charset
    cs = charset(); device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    label_fn, n_classes = label_fn_factory(args.granularity)

    cfg0 = _compose(args.emg2qwerty_root, args.source_users[0], args.data_root)
    module = instantiate(cfg0.module, optimizer=cfg0.optimizer, lr_scheduler=cfg0.lr_scheduler,
                         decoder=cfg0.decoder, _recursive_=False)
    module = module.load_from_checkpoint(args.checkpoint, optimizer=cfg0.optimizer,
                                         lr_scheduler=cfg0.lr_scheduler, decoder=cfg0.decoder).to(device).eval()
    feat = _feat_model(module).to(device)

    print(f"[{args.granularity}] n_classes={n_classes} chance={1/n_classes:.3f} — collecting source...", flush=True)
    Xtr, Ytr = _collect(args.source_users, module, feat, args.emg2qwerty_root, args.data_root,
                        "train", cs, label_fn, device, args.limit_sessions)
    print(f"  source frames={len(Ytr)}", flush=True)
    if len(Ytr) == 0: print("no frames"); return
    F = Xtr.shape[1]
    head = nn.Linear(F, n_classes).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
    Xd, Yd = Xtr.to(device), Ytr.to(device); bs = 8192
    for ep in range(args.epochs):
        perm = torch.randperm(len(Yd), device=device)
        for i in range(0, len(Yd), bs):
            idx = perm[i:i+bs]; opt.zero_grad()
            loss = lossf(head(Xd[idx]), Yd[idx]); loss.backward(); opt.step()
    with torch.no_grad():
        tr_acc = (head(Xd).argmax(-1) == Yd).float().mean().item()

    Xte, Yte = _collect(args.heldout_users, module, feat, args.emg2qwerty_root, args.data_root,
                        "test", cs, label_fn, device, args.limit_sessions)
    head.eval()
    with torch.no_grad():
        pred = head(Xte.to(device)).argmax(-1).cpu()
    acc = (pred == Yte).float().mean().item()
    f1 = _macro_f1(pred.numpy(), Yte.numpy(), n_classes)
    res = {"granularity": args.granularity, "n_classes": n_classes, "chance": round(1/n_classes, 4),
           "source_train_acc": round(tr_acc, 4), "crossuser_acc": round(acc, 4),
           "crossuser_macro_f1": round(f1, 4), "heldout_frames": int(len(Yte))}
    print("RESULT " + str(res), flush=True)
    if args.out:
        import json, os
        os.makedirs(args.out, exist_ok=True)
        json.dump(res, open(os.path.join(args.out, f"ladder_{args.granularity}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
