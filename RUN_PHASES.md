# Runbook — Phases 0, 0.5, 0.6 (execution-ready)

Authoritative gate logic: `EXPERIMENT_PLAN.md §4`. This file is the *how-to-run*. All heavy steps
are SLURM jobs (never the login node). Account `torch_pr_39_general`; adjust partitions per `sinfo`.

## What is already in place
- **Checkpoints + LM**: shipped in `external/emg2qwerty/models/` (git-lfs) — `generic.ckpt`
  (zero-shot anchor), `personalized-finetuned/user{0-7}.ckpt` (skyline), `lm/` (6-gram char KenLM).
- **Code**: `scripts/decode_nbest.py` (N-best decoder on emg2qwerty's `CTCBeamDecoder`),
  `scripts/phase0/run_nbest_cache.py`, `scripts/oracle_nbest_cer.py`,
  `scripts/phase06/train_hand_evidence_head.py`.
- **Dataset**: downloading to `/scratch/cl6707/datasets/emg2qwerty/` (308 GB, `aws s3 cp`).

## Step order

```bash
cd /scratch/cl6707/Projects/emg/reward_posterior_tta
mkdir -p logs

# 0. Build the conda env on $SCRATCH (one-time, ~30-60 min). CPU node.
sbatch env/build_env.sbatch

# 1. After the download finishes, extract the tarball -> data/ (HDF5 sessions).
#    Check the download:  tail -f /scratch/cl6707/datasets/emg2qwerty/download_aws.log
sbatch sbatch/extract_data.sbatch

# 2. PHASE 0 + 0.5 — N-best decode (generic.ckpt) over 8 held-out users + oracle CER gate. CPU.
#    Needs steps 0 and 1 done.  Writes reports/phase0_5_oracle_gate.txt.
sbatch sbatch/phase0_decode.sbatch

# 3. PHASE 0.6 — source hand-evidence head + cross-user AUC gate. x86 GPU (l40s).
#    Needs steps 0 and 1 done.  Writes reports/phase0_6_hand_gate.txt.
sbatch sbatch/phase06_head.sbatch
```

`phase0_decode` and `phase06_head` are independent (run in parallel once env+data are ready).
For a fast smoke test before full runs, add `--limit_sessions 1` to the python call in either sbatch.

## Phase 0 anchors (CER), optional cross-check via emg2qwerty's own harness
```bash
conda activate /scratch/cl6707/envs/emg2qwerty
cd external/emg2qwerty
ln -sfn /scratch/cl6707/datasets/emg2qwerty/data data   # repo expects ./data
# generic zero-shot, beam+LM, on held-out users (≈51.8% CER expected):
python -m emg2qwerty.train user="glob(user*)" \
  checkpoint=models/generic.ckpt train=False trainer.accelerator=cpu \
  decoder=ctc_beam hydra.launcher.mem_gb=64 --multirun
```

## Gate decisions (from EXPERIMENT_PLAN.md §4)
- **0.5**: oracle N-best CER ≤ ~0.30 → GO (record N); ≳ 0.40 → KILL (no headroom). `reports/phase0_5_oracle_gate.txt`.
- **0.6**: cross-user hand AUC ≥ ~0.70 → GO; ≈ 0.50 → demote `R_bio`. `reports/phase0_6_hand_gate.txt`.
