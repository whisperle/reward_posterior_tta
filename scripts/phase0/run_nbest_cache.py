"""Phase 0 / Phase 0.5 infra — build the N-best cache for held-out users from the FROZEN
generic emg2qwerty checkpoint. Reads emg2qwerty's own hydra config (user splits, model, transforms)
so the data/model wiring exactly matches the benchmark; decodes each held-out user's TEST sessions
with a beam decoder + the 6-gram char KenLM and writes the N-best cache consumed by
`oracle_nbest_cer.py` (Phase 0.5 gate) and all downstream rewards.

Labels are read ONLY to store the reference transcript for evaluation — never used for adaptation.

Example (run inside the emg2qwerty env, on a CPU compute node):
    PYTHONPATH=/.../reward_posterior_tta/scripts \\
    python phase0/run_nbest_cache.py \\
        --emg2qwerty_root /.../external/emg2qwerty \\
        --data_root       /scratch/cl6707/datasets/emg2qwerty/data \\
        --checkpoint      /.../external/emg2qwerty/models/generic.ckpt \\
        --users user0 user1 user2 user3 user4 user5 user6 user7 \\
        --cache_dir /scratch/cl6707/datasets/emg2qwerty/nbest_cache/generic \\
        --beam_size 200 --nbest 200
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path

import numpy as np
import torch


def _compose(emg2qwerty_root: str, user: str, data_root: str):
    """Compose emg2qwerty's hydra config for one held-out user (no hydra.main needed)."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_dir = str(Path(emg2qwerty_root, "config").resolve())
    if GlobalHydra().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="base",
            overrides=[
                f"user={user}",
                "train=False",
                # absolute root so the ${hydra:runtime.cwd} resolver isn't needed
                f"dataset.root={data_root}",
            ],
        )
    return cfg


def _session_paths(dataset_split, data_root: str):
    return [Path(data_root, f"{s['session']}.hdf5") for s in dataset_split]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emg2qwerty_root", required=True)
    p.add_argument("--data_root", required=True, help="dir of *.hdf5 session files (extracted dataset)")
    p.add_argument("--checkpoint", required=True, help="frozen generic.ckpt")
    p.add_argument("--users", nargs="+", default=[f"user{i}" for i in range(8)])
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--beam_size", type=int, default=200)
    p.add_argument("--nbest", type=int, default=200)
    p.add_argument("--max_labels", type=int, default=10,
                   help="max labels/timestep considered by the beam (-1 = all); raise for diversity")
    p.add_argument("--lm_weight", type=float, default=2.0)
    p.add_argument("--insertion_bonus", type=float, default=2.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit_sessions", type=int, default=0, help="0=all; else cap per user (smoke test)")
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.emg2qwerty_root).resolve()))
    from hydra.utils import instantiate
    from emg2qwerty import transforms as emg_transforms
    from emg2qwerty.charset import charset
    from emg2qwerty.data import WindowedEMGDataset
    from decode_nbest import build_nbest_decoder, write_nbest  # scripts/ on PYTHONPATH

    cs = charset()
    lm_path = str(Path(args.emg2qwerty_root, "models", "lm", "wikitext-103-6gram-charlm.bin").resolve())
    assert os.path.exists(lm_path), f"missing LM: {lm_path}"
    decoder = build_nbest_decoder(lm_path=lm_path, beam_size=args.beam_size,
                                  max_labels_per_timestep=args.max_labels,
                                  lm_weight=args.lm_weight, insertion_bonus=args.insertion_bonus)

    device = torch.device(args.device)
    module = None
    for user in args.users:
        cfg = _compose(args.emg2qwerty_root, user, args.data_root)

        if module is None:
            module = instantiate(cfg.module, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                                 decoder=cfg.decoder, _recursive_=False)
            module = module.load_from_checkpoint(
                args.checkpoint, optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler,
                decoder=cfg.decoder)
            module = module.to(device).eval()

        test_transform = emg_transforms.Compose([instantiate(c) for c in cfg.transforms[args.split]])
        sessions = _session_paths(cfg.dataset[args.split], args.data_root)
        if args.limit_sessions:
            sessions = sessions[: args.limit_sessions]

        for si, hdf5_path in enumerate(sessions):
            assert hdf5_path.exists(), f"missing session file: {hdf5_path}"
            ds = WindowedEMGDataset(hdf5_path, transform=test_transform,
                                    window_length=None, padding=(0, 0), jitter=False)
            loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                                                 collate_fn=WindowedEMGDataset.collate)
            for bi, batch in enumerate(loader):
                trial_id = f"{hdf5_path.stem}__seg{bi}"
                cache_path = os.path.join(args.cache_dir, user, f"{trial_id}.nbest.json")
                if os.path.exists(cache_path):
                    print(f"[{user}] {trial_id}  SKIP (cached)", flush=True)
                    continue
                t0 = time.time()
                inputs = batch["inputs"].to(device)           # (T, 1, ...)
                targets = batch["targets"][:, 0].cpu().numpy()  # (T_label,)
                with torch.no_grad():
                    emissions = module(inputs)                 # (T', 1, num_classes) log-probs
                emissions = emissions[:, 0].detach().cpu().numpy()
                reference = cs.labels_to_str(targets.tolist())
                hyps = decoder.nbest(emissions, n=args.nbest)
                write_nbest(args.cache_dir, user, trial_id, reference, hyps)
                dt = time.time() - t0
                top1 = hyps[0]["text"] if hyps else ""
                print(f"[{user}] {trial_id}  T'={emissions.shape[0]}  "
                      f"#hyps={len(hyps)}  {dt:.1f}s  ref[:40]={reference[:40]!r}  "
                      f"top1[:40]={top1[:40]!r}", flush=True)

    print(f"\nDONE. cache -> {args.cache_dir}\n"
          f"Next: PYTHONPATH=scripts python oracle_nbest_cer.py --cache_dir {args.cache_dir}")


if __name__ == "__main__":
    main()
