"""E3 (EXPERIMENT_PLAN_v2 §2) — the oracle-headroom diagnostic (proves C6; generalizes C1).

A label-free predictor of whether reward/re-ranking adaptation can EVER help a biosignal decoder:
from the model's emissions alone (no targets), compute per-session proxies that should track the
oracle N-best gap:
  * mean per-frame entropy           (high  -> diffuse, no committed hypotheses)
  * mean top-1 confidence            (low   -> uncertain)
  * blank-dominance fraction         (high  -> CTC collapses to blank, empty/garbage decodes)
  * active-frame fraction (>0.3 mass on a non-blank key)  (low -> few committed key frames)

Demonstration without a second dataset: compute these on (a) HELD-OUT users (model fails, ~51% CER)
vs (b) SOURCE-VAL sessions (model works). If the proxies cleanly separate the two regimes and the
held-out values sit in the 'no-headroom' end, the diagnostic predicts the (already-measured) failure
of E1/E2 and the Phase-0.5 KILL — i.e., it tells you a priori when label-free adaptation is futile.

Cheap: one forward pass per session, no beam search. CPU is fine.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch


def _compose(root, user, data_root):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path(root, "config").resolve())):
        return compose(config_name="base", overrides=[f"user={user}", "train=False",
                                                      f"dataset.root={data_root}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emg2qwerty_root", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--users", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit_sessions", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.emg2qwerty_root).resolve()))
    from hydra.utils import instantiate
    from emg2qwerty import transforms as T
    from emg2qwerty.charset import charset
    from emg2qwerty.data import WindowedEMGDataset
    from torch.utils.data import DataLoader
    cs = charset(); blank = cs.null_class
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cfg0 = _compose(args.emg2qwerty_root, args.users[0], args.data_root)
    module = instantiate(cfg0.module, optimizer=cfg0.optimizer, lr_scheduler=cfg0.lr_scheduler,
                         decoder=cfg0.decoder, _recursive_=False)
    module = module.load_from_checkpoint(args.checkpoint, optimizer=cfg0.optimizer,
                                         lr_scheduler=cfg0.lr_scheduler, decoder=cfg0.decoder).to(device).eval()

    per_session = []
    for user in args.users:
        cfg = _compose(args.emg2qwerty_root, user, args.data_root)
        transform = T.Compose([instantiate(c) for c in cfg.transforms[args.split]])
        sess = [Path(args.data_root, f"{s['session']}.hdf5") for s in cfg.dataset[args.split]]
        if args.limit_sessions: sess = sess[:args.limit_sessions]
        for hp in sess:
            if not hp.exists(): continue
            ds = WindowedEMGDataset(hp, transform=transform, window_length=None, padding=(0, 0), jitter=False)
            for batch in DataLoader(ds, batch_size=1, collate_fn=WindowedEMGDataset.collate):
                with torch.no_grad():
                    logp = module.model(batch["inputs"].to(device))[:, 0]   # (T, C) log-softmax
                p = logp.exp()
                ent = -(p * logp).sum(-1)                                    # (T,)
                top1 = p.max(-1).values                                      # (T,)
                argmax = p.argmax(-1)                                        # (T,)
                blank_frac = (argmax == blank).float().mean().item()
                nonblank_mass = 1.0 - p[:, blank]
                active_frac = (nonblank_mass > 0.3).float().mean().item()
                per_session.append({"user": user, "session": hp.stem,
                                    "mean_entropy": float(ent.mean()),
                                    "mean_top1": float(top1.mean()),
                                    "blank_frac": blank_frac,
                                    "active_frac": active_frac,
                                    "frames": int(logp.shape[0])})
                print(f"[{user}] {hp.stem[:24]} ent={ent.mean():.3f} top1={top1.mean():.3f} "
                      f"blank={blank_frac:.3f} active={active_frac:.3f}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    json.dump(per_session, open(os.path.join(args.out, f"{args.tag}.json"), "w"), indent=2)
    # summary
    def m(k): return float(np.mean([s[k] for s in per_session])) if per_session else float("nan")
    print(f"\nSUMMARY {args.tag} (n={len(per_session)}): "
          f"entropy={m('mean_entropy'):.3f} top1={m('mean_top1'):.3f} "
          f"blank_frac={m('blank_frac'):.3f} active_frac={m('active_frac'):.3f}", flush=True)


if __name__ == "__main__":
    main()
