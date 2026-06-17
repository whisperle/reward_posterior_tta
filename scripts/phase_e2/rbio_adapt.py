"""E2 (EXPERIMENT_PLAN_v2 §2) — R_bio-driven label-free pre-decode adaptation. DECISIVE gate G-B.

Claim under test (C4): adapting the frozen decoder with a LABEL-FREE target derived from the
cross-user-TRANSFERABLE coarse biosignal evidence (hand laterality; Phase 0.6 head, AUC 0.994)
recovers cross-user CER and beats generic TTA (E1) — i.e., biosignal-specific structure is the
source of the gain, not the optimizer.

Mechanism (evidence-consistency):
  * teacher = source-trained hand-evidence head H applied to the FROZEN encoder's penultimate
    features -> per-frame P_hand(L/R). Reliable cross-user (Phase 0.6). Fixed target (no labels).
  * student = the adapted decoder. Its per-frame char distribution implies a hand distribution via
    the QWERTY map (sum char-prob over left keys vs right keys).
  * loss = CE(implied_hand_student, teacher_hand) on confident+active frames
           + lambda * KL(p_char_student || p_char_frozen)   (anti-drift anchor to source).
  Adapt only phi = {all norm affine} + {final char Linear}. Eval greedy CER on held-out test sessions.

Compare against E1's none/AdaBN/TENT/SUTA. GATE G-B: beats generic TTA + Recovery>25% (see plan).
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn


def _compose(root, user, data_root):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path(root, "config").resolve())):
        return compose(config_name="base", overrides=[f"user={user}", "train=False",
                                                      f"dataset.root={data_root}"])


def _load_module(cfg, ckpt, device):
    from hydra.utils import instantiate
    m = instantiate(cfg.module, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                    decoder=cfg.decoder, _recursive_=False)
    m = m.load_from_checkpoint(ckpt, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                              decoder=cfg.decoder).to(device).eval()
    return m


def _feat_model(module):
    return nn.Sequential(*list(module.model.children())[:-2])  # up to TDSConvEncoder output


def _hand_class_masks(cs, device):
    """Per-class (num_classes,) masks: left keys, right keys (neutral/blank excluded)."""
    from rewards.qwerty_hand_timing import key_to_hand
    L = torch.zeros(cs.num_classes); R = torch.zeros(cs.num_classes)
    for lab in range(cs.num_classes):
        if lab == cs.null_class:
            continue
        try:
            h = key_to_hand(cs.label_to_char(lab))
        except Exception:
            h = "N"
        if h == "L": L[lab] = 1.0
        elif h == "R": R[lab] = 1.0
    return L.to(device), R.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emg2qwerty_root", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hand_head", required=True, help="hand_head.pt saved by phase06 (teacher)")
    ap.add_argument("--user", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=1.0, help="KL-to-source anchor weight")
    ap.add_argument("--conf", type=float, default=0.9, help="teacher confidence threshold")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="rbio")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit_adapt", type=int, default=0)
    ap.add_argument("--limit_eval", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.emg2qwerty_root).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hydra.utils import instantiate
    from emg2qwerty import transforms as T
    from emg2qwerty.charset import charset
    from emg2qwerty.data import WindowedEMGDataset
    from emg2qwerty.decoder import CTCGreedyDecoder
    from torch.utils.data import ConcatDataset, DataLoader
    from eval.metrics import cer
    cs = charset(); device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    Lmask, Rmask = _hand_class_masks(cs, device)

    cfg = _compose(args.emg2qwerty_root, args.user, args.data_root)
    frozen = _load_module(cfg, args.checkpoint, device)         # teacher / anchor (no grad)
    student = _load_module(cfg, args.checkpoint, device)        # adapted
    for p in frozen.parameters(): p.requires_grad_(False)
    feat_frozen = _feat_model(frozen).eval()

    # teacher head
    hd = torch.load(args.hand_head, map_location=device)
    F = hd["in_features"]
    head = (nn.Sequential(nn.Linear(F, hd["hidden"]), nn.ReLU(), nn.Linear(hd["hidden"], 2))
            if hd.get("hidden", 0) else nn.Linear(F, 2)).to(device)
    head.load_state_dict(hd["state_dict"]); head.eval()
    for p in head.parameters(): p.requires_grad_(False)

    # adaptable phi = norm affine + final char Linear
    for p in student.parameters(): p.requires_grad_(False)
    phi = []
    for m in student.model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            for q in (m.weight, m.bias):
                if q is not None: q.requires_grad_(True); phi.append(q)
        if isinstance(m, nn.BatchNorm2d):
            m.train()
    final_linear = list(student.model.children())[-2]
    for q in (final_linear.weight, final_linear.bias):
        q.requires_grad_(True); phi.append(q)
    opt = torch.optim.Adam(phi, lr=args.lr)

    transform = T.Compose([instantiate(c) for c in cfg.transforms["val"]])
    wl = int(cfg.datamodule.window_length); pad = tuple(int(v) for v in cfg.datamodule.padding)
    tr = [Path(args.data_root, f"{s['session']}.hdf5") for s in cfg.dataset["train"]]
    if args.limit_adapt: tr = tr[:args.limit_adapt]
    dss = [WindowedEMGDataset(p, transform=transform, window_length=wl, padding=pad, jitter=False)
           for p in tr if p.exists()]
    loader = DataLoader(ConcatDataset(dss), batch_size=16, shuffle=True, num_workers=2,
                        collate_fn=WindowedEMGDataset.collate)

    t0 = time.time(); it = iter(loader); done = 0; logged = {}
    while done < args.steps:
        try: batch = next(it)
        except StopIteration: it = iter(loader); batch = next(it)
        x = batch["inputs"].to(device)
        with torch.no_grad():
            feats = feat_frozen(x)                       # (T,N,F)
            t_logits = head(feats)                       # (T,N,2)
            t_p = t_logits.softmax(-1)                   # P(L),P(R) teacher
            t_conf, t_lab = t_p.max(-1)                  # confidence, argmax hand
            logp_frozen = frozen.model(x)               # (T,N,C)
        logp_stu = student.model(x)                      # (T,N,C)
        p_stu = logp_stu.exp()
        pL = (p_stu * Lmask).sum(-1); pR = (p_stu * Rmask).sum(-1)
        denom = (pL + pR).clamp_min(1e-6)
        implied = torch.stack([pL / denom, pR / denom], dim=-1).clamp_min(1e-6)  # (T,N,2)
        # active+confident frames: teacher confident AND student assigns mass to a hand key
        active = (pL + pR) > 0.3
        mask = (t_conf > args.conf) & active
        if mask.any():
            cons = Fnn.nll_loss(implied[mask].log(), t_lab[mask])
        else:
            cons = torch.zeros((), device=device)
        anchor = Fnn.kl_div(logp_stu, logp_frozen, log_target=True, reduction="batchmean")
        loss = cons + args.lam * anchor
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(phi, 1.0); opt.step(); done += 1
        if done in (1, args.steps): logged[done] = (float(cons), float(anchor), float(mask.float().mean()))
    student.eval()

    # eval greedy CER
    dec = CTCGreedyDecoder()
    te = [Path(args.data_root, f"{s['session']}.hdf5") for s in cfg.dataset["test"]]
    if args.limit_eval: te = te[:args.limit_eval]
    num = den = 0.0
    for p in te:
        if not p.exists(): continue
        ds = WindowedEMGDataset(p, transform=transform, window_length=None, padding=(0, 0), jitter=False)
        for batch in DataLoader(ds, batch_size=1, collate_fn=WindowedEMGDataset.collate):
            with torch.no_grad():
                emis = student.model(batch["inputs"].to(device))[:, 0].cpu().numpy()
            ref = cs.labels_to_str(batch["targets"][:, 0].numpy().tolist())
            dec.reset(); pred = dec.decode(emissions=emis, timestamps=np.arange(len(emis))).text
            num += cer(ref, pred) * max(1, len(ref)); den += max(1, len(ref))
    res = {"user": args.user, "method": "rbio", "steps": args.steps, "lr": args.lr, "lam": args.lam,
           "conf": args.conf, "greedy_cer": num / max(1.0, den), "trace": logged,
           "seconds": round(time.time() - t0, 1)}
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, f"{args.tag}_{args.user}.json"), "w"), indent=2)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
