"""E1 (EXPERIMENT_PLAN_v2 §2) — Pre-decode adaptation bake-off. DECISIVE gate G-A.

Claim under test (C3): label-free, source-free adaptation of the FROZEN decoder's normalization
parameters (BatchNorm stats/affine + LayerNorm affine) — applied BEFORE decoding — lowers cross-user
CER and can OPEN oracle N-best headroom, unlike post-hoc reward re-ranking (which is support-bounded).

Per held-out user: adapt on the user's OWN sessions WITHOUT labels (the emg2qwerty personalization-
train split, used label-free), then evaluate CER on the user's held-out TEST sessions. Methods:
  none  : no adaptation (reproduces the ~51% zero-shot floor)
  adabn : recompute BatchNorm running stats on the target user's unlabeled stream (AdaBN, arXiv:1603.04779)
  tent  : entropy-minimization on norm affine params (TENT, arXiv:2006.10726)
  suta  : entropy + minimum-class-confusion on norm affine (SUTA for CTC, arXiv:2203.14222)
  memo  : augmentation-marginal entropy on norm affine (MEMO, arXiv:2110.09506)

Model norm layers (emg2qwerty TDSConvCTCModule): SpectrogramNorm.batch_norm = nn.BatchNorm2d(32);
each TDSConv2dBlock / TDSFullyConnectedBlock has an nn.LayerNorm. We adapt only these (norm-only TTA).

Outputs JSON per (method,user): greedy CER, and (if --nbest) beam+LM CER + oracle N-best CER.
Greedy CER is the cheap leading indicator; oracle is the decisive headroom test.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def _compose(emg2qwerty_root: str, user: str, data_root: str):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    cfgdir = str(Path(emg2qwerty_root, "config").resolve())
    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=cfgdir):
        return compose(config_name="base",
                       overrides=[f"user={user}", "train=False", f"dataset.root={data_root}"])


def _norm_modules(model):
    return [m for m in model.modules() if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm))]


def _collect_affine(model):
    params = []
    for m in _norm_modules(model):
        for p in (getattr(m, "weight", None), getattr(m, "bias", None)):
            if p is not None:
                params.append(p)
    return params


def _entropy(logp):  # logp: (T, N, C) log-softmax
    p = logp.exp()
    return -(p * logp).sum(-1).mean()


def _marginal_entropy(logp):  # entropy of the batch-average class distribution (IM diversity term)
    p_bar = logp.exp().reshape(-1, logp.shape[-1]).mean(0).clamp_min(1e-8)  # (C,)
    return -(p_bar * p_bar.log()).sum()


def _im_loss(logp, im_beta):
    """Information maximization (SHOT, Liang 2020): minimize per-frame entropy while MAXIMIZING the
    marginal class entropy. The marginal term prevents the CTC blank-collapse (every frame -> blank,
    which trivially minimizes per-frame entropy and yields empty decodings / CER~1.0)."""
    return _entropy(logp) - im_beta * _marginal_entropy(logp)


def _mcc(logp):  # minimum class confusion (SUTA): penalize inter-class correlation
    p = logp.exp().reshape(-1, logp.shape[-1])      # (TN, C)
    cov = p.t() @ p                                  # (C, C)
    cov = cov / cov.sum(1, keepdim=True).clamp_min(1e-8)
    off = cov - torch.diag(torch.diag(cov))
    return off.sum(1).mean()


def _augment(inputs):  # inputs (T,N,bands,C,freq); EMG-space augs for MEMO/R_sc
    x = inputs.clone()
    # channel dropout: zero a random electrode channel per band
    if x.shape[3] > 1:
        c = torch.randint(0, x.shape[3], (1,)).item()
        x[:, :, :, c, :] = 0.0
    # gain jitter
    x = x * (0.8 + 0.4 * torch.rand(1, device=x.device))
    # small temporal shift
    s = int(torch.randint(-5, 6, (1,)).item())
    if s != 0:
        x = torch.roll(x, shifts=s, dims=0)
    return x


def _windows(emg2qwerty_root, cfg, data_root, transform, split, limit=0):
    from emg2qwerty.data import WindowedEMGDataset
    wl = int(cfg.datamodule.window_length)
    pad = tuple(int(v) for v in cfg.datamodule.padding)
    sessions = [Path(data_root, f"{s['session']}.hdf5") for s in cfg.dataset[split]]
    if limit:
        sessions = sessions[:limit]
    dss = [WindowedEMGDataset(p, transform=transform, window_length=wl, padding=pad, jitter=False)
           for p in sessions if p.exists()]
    from torch.utils.data import ConcatDataset, DataLoader
    return DataLoader(ConcatDataset(dss), batch_size=16, shuffle=True, num_workers=2,
                      collate_fn=WindowedEMGDataset.collate)


def adapt(method, module, loader, device, steps, lr, im_beta=1.0):
    model = module.model
    if method == "none":
        return
    if method == "adabn":
        # Recompute BatchNorm running stats on the unlabeled target stream.
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats(); m.momentum = None; m.train()
        with torch.no_grad():
            for batch in loader:
                model(batch["inputs"].to(device))
        model.eval()
        return
    # TENT / SUTA / MEMO: optimize norm affine by an unsupervised loss.
    for p in model.parameters():
        p.requires_grad_(False)
    affine = _collect_affine(model)
    for p in affine:
        p.requires_grad_(True)
    for m in model.modules():            # use batch stats during adaptation
        if isinstance(m, nn.BatchNorm2d):
            m.train()
    opt = torch.optim.Adam(affine, lr=lr)
    it, done = iter(loader), 0
    while done < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        x = batch["inputs"].to(device)
        opt.zero_grad()
        if method == "memo":
            # augmentation-marginal entropy (consistency) + IM diversity anti-collapse
            logps = [model(_augment(x)) for _ in range(4)]
            p_bar = torch.stack([lp.exp() for lp in logps]).mean(0).clamp_min(1e-8)
            consistency = -(p_bar * p_bar.log()).sum(-1).mean()
            mean_logp = torch.stack([lp for lp in logps]).mean(0)
            loss = consistency - im_beta * _marginal_entropy(mean_logp)
        else:
            logp = model(x)
            loss = _im_loss(logp, im_beta)
            if method == "suta":
                loss = loss + 0.3 * _mcc(logp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(affine, 1.0)
        opt.step(); done += 1
    model.eval()


def greedy_cer(module, cfg, emg2qwerty_root, data_root, transform, device, cer_fn, cs, limit=0):
    from emg2qwerty.data import WindowedEMGDataset, LabelData
    from emg2qwerty.decoder import CTCGreedyDecoder
    dec = CTCGreedyDecoder()
    sessions = [Path(data_root, f"{s['session']}.hdf5") for s in cfg.dataset["test"]]
    if limit:
        sessions = sessions[:limit]
    num = den = 0.0
    from torch.utils.data import DataLoader
    for p in sessions:
        if not p.exists():
            continue
        ds = WindowedEMGDataset(p, transform=transform, window_length=None, padding=(0, 0), jitter=False)
        for batch in DataLoader(ds, batch_size=1, collate_fn=WindowedEMGDataset.collate):
            with torch.no_grad():
                emis = module(batch["inputs"].to(device))[:, 0].cpu().numpy()
            ref = cs.labels_to_str(batch["targets"][:, 0].numpy().tolist())
            dec.reset()
            pred = dec.decode(emissions=emis, timestamps=np.arange(len(emis))).text
            num += cer_fn(ref, pred) * max(1, len(ref)); den += max(1, len(ref))
    return num / max(1.0, den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emg2qwerty_root", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--method", required=True, choices=["none", "adabn", "tent", "suta", "memo"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--im_beta", type=float, default=1.0, help="marginal-entropy (anti-collapse) weight")
    ap.add_argument("--out", required=True, help="results dir; writes <tag>_<user>.json")
    ap.add_argument("--tag", default="", help="output filename tag (default=method); use for HP sweeps")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit_adapt", type=int, default=0)
    ap.add_argument("--limit_eval", type=int, default=0)
    ap.add_argument("--dump_nbest_dir", default="", help="if set, decode N-best on the ADAPTED model "
                    "into this cache dir (for the oracle-headroom half of gate G-A)")
    ap.add_argument("--nbest", type=int, default=200)
    ap.add_argument("--beam_size", type=int, default=200)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.emg2qwerty_root).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
    from hydra.utils import instantiate
    from emg2qwerty import transforms as T
    from emg2qwerty.charset import charset
    from eval.metrics import cer
    cs = charset()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cfg = _compose(args.emg2qwerty_root, args.user, args.data_root)
    module = instantiate(cfg.module, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                         decoder=cfg.decoder, _recursive_=False)
    module = module.load_from_checkpoint(args.checkpoint, optimizer=cfg.optimizer,
                                         lr_scheduler=cfg.lr_scheduler, decoder=cfg.decoder).to(device)
    module.eval()
    transform = T.Compose([instantiate(c) for c in cfg.transforms["val"]])

    t0 = time.time()
    loader = _windows(args.emg2qwerty_root, cfg, args.data_root, transform, "train", args.limit_adapt)
    adapt(args.method, module, loader, device, args.steps, args.lr, args.im_beta)
    g = greedy_cer(module, cfg, args.emg2qwerty_root, args.data_root, transform, device, cer, cs,
                   args.limit_eval)
    res = {"user": args.user, "method": args.method, "steps": args.steps, "lr": args.lr,
           "im_beta": args.im_beta, "greedy_cer": g, "seconds": round(time.time() - t0, 1)}
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or args.method
    json.dump(res, open(os.path.join(args.out, f"{tag}_{args.user}.json"), "w"), indent=2)
    print(json.dumps(res), flush=True)

    # Optional: decode N-best on the ADAPTED model so the oracle-headroom half of gate G-A is testable.
    if args.dump_nbest_dir:
        from emg2qwerty.data import WindowedEMGDataset
        from torch.utils.data import DataLoader
        from decode_nbest import build_nbest_decoder, write_nbest
        lm = str(Path(args.emg2qwerty_root, "models", "lm", "wikitext-103-6gram-charlm.bin").resolve())
        dec = build_nbest_decoder(lm_path=lm, beam_size=args.beam_size)
        sessions = [Path(args.data_root, f"{s['session']}.hdf5") for s in cfg.dataset["test"]]
        if args.limit_eval:
            sessions = sessions[: args.limit_eval]
        for p in sessions:
            if not p.exists():
                continue
            ds = WindowedEMGDataset(p, transform=transform, window_length=None, padding=(0, 0), jitter=False)
            for bi, batch in enumerate(DataLoader(ds, batch_size=1, collate_fn=WindowedEMGDataset.collate)):
                with torch.no_grad():
                    emis = module(batch["inputs"].to(device))[:, 0].cpu().numpy()
                ref = cs.labels_to_str(batch["targets"][:, 0].numpy().tolist())
                hyps = dec.nbest(emis, n=args.nbest)
                write_nbest(os.path.join(args.dump_nbest_dir, tag), args.user,
                            f"{p.stem}__seg{bi}", ref, hyps)
        print(f"dumped adapted N-best -> {args.dump_nbest_dir}/{tag}", flush=True)


if __name__ == "__main__":
    main()
