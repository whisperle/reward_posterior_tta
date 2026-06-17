"""Phase 0.6 (plan F2) — the R_bio gate: does a SOURCE-trained per-frame hand-evidence head
transfer to unseen users?

R_hand rewards agreement between the hand a candidate's keys imply (QWERTY layout) and a per-frame
hand-evidence signal `h_hat_x` read from the bilateral wrist EMG. That signal is itself produced by
a source-trained head — which suffers the SAME cross-user shift we're trying to fix. If the head is
near chance on held-out users, R_hand is circular and must be demoted (plan §4.1 F2).

This script:
  1. Freezes the generic emg2qwerty model; taps its penultimate per-frame features (before the final
     Linear): nn.Sequential(SpectrogramNorm, MLP, Flatten, TDSConvEncoder) -> (T, N, num_features).
  2. Builds per-frame hand targets by CTC FORCED-ALIGNMENT of the reference transcript against the
     model emissions (torchaudio.functional.forced_align), labelling each frame aligned to a
     left-hand key 'L' (0) or right-hand key 'R' (1); other frames are masked out. Using the model's
     own emissions for alignment avoids any unix-time<->frame-rate bookkeeping.
  3. Trains a small head (features -> 2) on SOURCE-train users (generic.yaml).
  4. Reports per-frame hand-classification AUC/accuracy on HELD-OUT users.

GATE:  cross-user AUC >= ~0.70  -> GO (R_hand is a real reward; wire `hand_evidence_fn` to this head)
       cross-user AUC ~ 0.50    -> KILL/down-weight R_bio (circular). See rewards/qwerty_hand_timing.py.

Run inside the emg2qwerty env on an x86 GPU node (l40s/a100). See sbatch/phase06_head.sbatch.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# QWERTY -> hand. Reuse the exact map from the reward module (single source of truth).
def _load_hand_map():
    from rewards.qwerty_hand_timing import key_to_hand
    return key_to_hand


def _compose(emg2qwerty_root: str, user: str, data_root: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    config_dir = str(Path(emg2qwerty_root, "config").resolve())
    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        return compose(config_name="base",
                       overrides=[f"user={user}", "train=False", f"dataset.root={data_root}"])


def _feature_model(module) -> nn.Module:
    """Frozen per-frame feature extractor = everything up to (not incl.) the final Linear+LogSoftmax."""
    layers = list(module.model.children())
    feat = nn.Sequential(*layers[:-2])  # drop Linear + LogSoftmax
    for p in feat.parameters():
        p.requires_grad_(False)
    return feat.eval()


def _iter_session_frames(module, feat_model, transform, hdf5_path, charset, key_to_hand, device):
    """Yield (features[T,F], hand_target[T] in {-1,0,1}) for one session via forced alignment."""
    from emg2qwerty.data import WindowedEMGDataset
    import torchaudio.functional as AF

    ds = WindowedEMGDataset(hdf5_path, transform=transform, window_length=None,
                            padding=(0, 0), jitter=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                                         collate_fn=WindowedEMGDataset.collate)
    for batch in loader:
        inputs = batch["inputs"].to(device)                 # (T, 1, ...)
        targets = batch["targets"][:, 0].to(device).long()  # (L,)
        if targets.numel() == 0:
            continue
        with torch.no_grad():
            emissions = module(inputs)                       # (T', 1, C) log-probs
            feats = feat_model(inputs)[:, 0]                 # (T', F)
        logp = emissions[:, 0]                               # (T', C)
        Tp = logp.shape[0]
        # Forced alignment of the reference label sequence against emissions.
        # Run on CPU for portability (torchaudio's CUDA forced_align support varies by build).
        try:
            logp_cpu = logp.detach().cpu()
            tgt_cpu = targets.detach().cpu().to(torch.int32)
            aligned, _ = AF.forced_align(
                logp_cpu.unsqueeze(0), tgt_cpu.unsqueeze(0),
                input_lengths=torch.tensor([Tp]),
                target_lengths=torch.tensor([tgt_cpu.numel()]),
                blank=charset.null_class,
            )
            path = aligned[0].numpy()                         # (T',) token id per frame (blank or label)
        except Exception as e:
            print(f"  forced_align failed ({e}); skipping {hdf5_path.name}", flush=True)
            continue
        hand = np.full(Tp, -1, dtype=np.int64)               # -1 = mask
        for t in range(Tp):
            lab = int(path[t])
            if lab == charset.null_class:
                continue
            ch = charset.label_to_char(lab)
            h = key_to_hand(ch)
            if h == "L":
                hand[t] = 0
            elif h == "R":
                hand[t] = 1
        yield feats.cpu(), torch.from_numpy(hand)


def _collect(users, module, feat_model, emg2qwerty_root, data_root, split, charset, key_to_hand,
             device, limit_sessions=0):
    from hydra.utils import instantiate
    from emg2qwerty import transforms as emg_transforms
    X, Y = [], []
    for user in users:
        cfg = _compose(emg2qwerty_root, user, data_root)
        transform = emg_transforms.Compose([instantiate(c) for c in cfg.transforms[split]])
        sessions = [Path(data_root, f"{s['session']}.hdf5") for s in cfg.dataset[split]]
        if limit_sessions:
            sessions = sessions[:limit_sessions]
        for hp in sessions:
            for feats, hand in _iter_session_frames(module, feat_model, transform, hp, charset,
                                                    key_to_hand, device):
                m = hand >= 0
                if m.any():
                    X.append(feats[m]); Y.append(hand[m])
    if not X:
        return torch.empty(0), torch.empty(0)
    return torch.cat(X), torch.cat(Y)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Binary AUC via rank statistic (no sklearn dependency)."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos = labels.sum(); n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emg2qwerty_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--source_users", nargs="+", default=["generic"])
    p.add_argument("--heldout_users", nargs="+", default=[f"user{i}" for i in range(8)])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=0, help="0=linear head; >0=one hidden layer of this size")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit_sessions", type=int, default=0, help="smoke-test cap per user")
    p.add_argument("--go_auc", type=float, default=0.70)
    p.add_argument("--save_head", default="", help="if set, torch.save the trained head for E2 (teacher)")
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.emg2qwerty_root).resolve()))
    from hydra.utils import instantiate
    from emg2qwerty.charset import charset
    key_to_hand = _load_hand_map()
    cs = charset()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cfg0 = _compose(args.emg2qwerty_root, args.source_users[0], args.data_root)
    module = instantiate(cfg0.module, optimizer=cfg0.optimizer, lr_scheduler=cfg0.lr_scheduler,
                         decoder=cfg0.decoder, _recursive_=False)
    module = module.load_from_checkpoint(args.checkpoint, optimizer=cfg0.optimizer,
                                         lr_scheduler=cfg0.lr_scheduler, decoder=cfg0.decoder)
    module = module.to(device).eval()
    feat_model = _feature_model(module).to(device)

    print("Collecting SOURCE training frames (forced-aligned hand targets) ...", flush=True)
    Xtr, Ytr = _collect(args.source_users, module, feat_model, args.emg2qwerty_root, args.data_root,
                        "train", cs, key_to_hand, device, args.limit_sessions)
    print(f"  source frames: {len(Ytr)}  (L={int((Ytr==0).sum())} R={int((Ytr==1).sum())})", flush=True)
    if len(Ytr) == 0:
        print("No source frames — check data_root / extraction."); return

    F = Xtr.shape[1]
    if args.hidden > 0:
        head = nn.Sequential(nn.Linear(F, args.hidden), nn.ReLU(), nn.Linear(args.hidden, 2))
    else:
        head = nn.Linear(F, 2)
    head = head.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()

    Xtr_d, Ytr_d = Xtr.to(device), Ytr.to(device)
    bs = 8192
    for ep in range(args.epochs):
        head.train(); perm = torch.randperm(len(Ytr_d), device=device); tot = 0.0
        for i in range(0, len(Ytr_d), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(head(Xtr_d[idx]), Ytr_d[idx])
            loss.backward(); opt.step(); tot += loss.item() * len(idx)
        print(f"  epoch {ep+1}/{args.epochs}  train CE {tot/len(Ytr_d):.4f}", flush=True)

    # Cross-user evaluation (held-out users — the gate).
    print("\nCollecting HELD-OUT frames (cross-user) ...", flush=True)
    Xte, Yte = _collect(args.heldout_users, module, feat_model, args.emg2qwerty_root, args.data_root,
                        "test", cs, key_to_hand, device, args.limit_sessions)
    print(f"  held-out frames: {len(Yte)}", flush=True)
    head.eval()
    with torch.no_grad():
        probs = torch.softmax(head(Xte.to(device)), dim=-1)[:, 1].cpu().numpy()  # P(right hand)
    y = Yte.numpy()
    auc = _auc(probs, y)
    acc = float(((probs >= 0.5).astype(int) == y).mean())
    print(f"\n=== Phase 0.6 cross-user hand-evidence head ===")
    print(f"  AUC(P(right)) = {auc:.3f}   accuracy = {acc:.3f}   (chance 0.50)")
    verdict = "GO — R_hand is a real cross-user reward" if (auc == auc and auc >= args.go_auc) \
        else "KILL/DOWN-WEIGHT R_bio — head does not transfer (circular). See plan §4.1 F2."
    print(f"  VERDICT: {verdict}")

    if args.save_head:
        Path(args.save_head).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": head.state_dict(), "in_features": F, "hidden": args.hidden,
                    "auc": auc, "acc": acc, "label_index": {"L": 0, "R": 1}}, args.save_head)
        print(f"  saved hand-evidence head (teacher for E2) -> {args.save_head}")


if __name__ == "__main__":
    main()
