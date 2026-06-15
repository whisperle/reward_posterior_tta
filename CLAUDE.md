# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this project is

**Reward-Posterior Test-Time Adaptation for cross-subject EMG sequence decoding.** Label-free,
source-free personalization of a frozen biosignal sequence decoder. A generic cross-user model is
unusable on a new subject (emg2qwerty ~51.8% CER); we adapt with **no labels** by distilling a
reward-tilted target distribution `q_R(y|x) ∝ p_{θ0}(y|x)·exp(τ·R(y,x))` over decoded N-best
hypotheses into a small adapter via a KL objective.

**The novelty is the biosignal reward family (especially `R_bio`) and the first label-free
cross-user result on emg2qwerty — NOT the optimizer.** The `q_R` + KL objective is reward-weighted
regression (Peters & Schaal 2007; "RL as inference", Levine 2018), a deliberately stable choice.
Never describe the work as "we applied RL to emg2qwerty." Keep this novelty boundary intact in any
code comments, docstrings, or writing you produce.

This is a **research repo in skeleton stage**: the math is implemented where self-contained; the
emg2qwerty model/repo wiring is marked `TODO`. It is not yet a git repository.

## Where things are

- `EXPERIMENT_PLAN.md` — the authoritative, gated, fail-fast plan. **Read this before changing
  experiment logic.** Phases, kill-gates, and go/no-go criteria live here.
- `README.md` — short orientation + the self-contained check commands.
- `reports/` — `feasibility_review.md` (risks + fixes F1–F6), `deep_research_findings.md` (verified
  literature), `EMG Reward Calibration Plan.md` (source plan).
- `scripts/` — runnable skeletons:
  - `adapt/reward_posterior.py` — `q_R` + KL-distillation core (math done; self-test included).
  - `rewards/` — `base` (composite + per-batch z-norm), `lm_reward`, `multiview_consistency`
    (`R_sc` ≈ MEMO), `qwerty_hand_timing` (`R_bio`, the novel one), `speech_articulatory`.
  - `baselines/` — `lm_rescore`, `self_training`, `tent`, `adabn`, `memo` (the bake-off arms).
  - `eval/` — `metrics` (CER/WER), `recovery_fraction`, `paired_bootstrap`.
  - `decode_nbest.py` (N-best decode + cache), `oracle_nbest_cer.py` (Phase 0.5 decisive gate).

## Critical path (do not reorder gates)

1. **Phase 0.5** `oracle_nbest_cer.py` — is there headroom in the N-best? KILL if oracle CER ≳ 40%.
2. **Phase 0.6** — does the `R_bio` hand-evidence head transfer cross-user? Demote `R_bio` if near chance.
3. **Phase 1 bake-off** — reward-posterior vs self-training + MEMO/TENT/AdaBN + alignment. Go/no-go
   in `EXPERIMENT_PLAN.md §4`.

These gates are fail-fast by design. Don't build downstream phases before the upstream gate passes,
and don't soften a gate's exit criterion without flagging it.

## Conventions

- **Python 3.12**, PyTorch. Code style is framework-agnostic: modules operate on per-hypothesis
  log-prob / reward tensors, with the model plugged in via closures (see `adapt/reward_posterior.py`
  `score_hypotheses` / `score_hypotheses_adapt`). Preserve this model-agnostic boundary.
- Rewards return a per-hypothesis vector `R[N]` for one input and its N-best, and are **z-normalized
  per adaptation batch** before combination (`rewards/base.py: znorm`). Keep new rewards to this
  interface (`Reward` Protocol).
- Each script with computable math carries a `if __name__ == "__main__":` **self-test** on synthetic
  data (no model/GPU needed). Add one for any new self-contained module.
- Mark model/repo integration points with explicit `TODO` comments.

### Run the self-contained checks
```bash
cd scripts
PYTHONPATH=. python adapt/reward_posterior.py      # q_R / KL self-test
PYTHONPATH=. python rewards/qwerty_hand_timing.py  # QWERTY hand-map self-test
python eval/recovery_fraction.py --zeroshot 0.518 --method 0.40 --personalized 0.069
```

---

## NYU HPC (Torch cluster) + Singularity usage

This repo lives on the NYU **Torch** HPC cluster. Key facts probed from the environment:

- **Login node** `torch-login-a-*` is `x86_64`. **GPU compute nodes are Grace-Hopper** (`gh[001-015]`
  H100, `gh[101-130]` H200) — these are likely **`aarch64` (ARM)**. ⚠️ Always confirm arch on the
  actual compute node (`uname -m`) before assuming pip wheels / container images match — cross-arch
  mismatches are the #1 gotcha here. Build/pull ARM images for GPU jobs.
- **Scheduler:** SLURM (`sbatch`, `srun`, `squeue`, `sinfo`). GPU partitions include
  `h100`, `h100_tandon`, `h200`, `h200_public`, etc.
- **Accounts** (use with `--account=`): `torch_pr_158_general`, `torch_pr_39_general`,
  `torch_pr_39_tandon_advanced`. Confirm the right one with `sacctmgr -nP show assoc user=$USER`.
- **Modules:** `module load singularity-ce/4.3.3` (alias `apptainer`), `anaconda3/2025.06`,
  CUDA-enabled stacks. `module avail` to list.
- **Storage:** code/data on `$SCRATCH` (`/scratch/cl6707`, purged periodically — not for long-term
  archival). `$HOME` is small. Check usage with `myquota`.
- **Never run heavy work on the login node.** Use `srun` (interactive) or `sbatch` (batch).

### Working rules for Claude on this cluster

- **Do not submit, cancel, or modify SLURM jobs without explicit user approval.** The user has live
  jobs running (e.g. on partition `cs`). Inspect freely (`squeue -u $USER`, `sacct`), act only when asked.
- Prefer writing/editing `sbatch` scripts and letting the user submit, unless told to submit.
- Keep large artifacts (N-best caches, checkpoints) under `$SCRATCH`, not `$HOME` or the repo.

### Interactive GPU session
```bash
srun --account=torch_pr_39_general --partition=h100 --gres=gpu:1 \
     --cpus-per-task=8 --mem=64G --time=02:00:00 --pty /bin/bash
```

### Singularity / Apptainer pattern (preferred for reproducible runs)

The NYU pattern is a **CUDA `.sif` image + a writable ext3 overlay** that holds a conda/venv env, so
the host filesystem stays clean and the env is portable.

```bash
module load singularity-ce/4.3.3

# 1. One-time: create a writable overlay to hold your Python env.
#    (Copy a blank overlay-fs-ext3 image from the cluster's public share if available, else mkfs.)
SIF=/scratch/cl6707/containers/cuda-pytorch.sif        # an ARM CUDA image for the gh* nodes
OVERLAY=/scratch/cl6707/containers/overlay-pytorch.ext3

# 2. Enter the container with GPU + overlay; install env once inside (conda/venv on the overlay).
singularity exec --nv \
  --overlay ${OVERLAY}:rw \
  ${SIF} /bin/bash
#   (inside) set up Miniforge/venv on /ext3, pip install torch etc. — pick aarch64 wheels.

# 3. Run a job read-only against the same overlay.
singularity exec --nv \
  --overlay ${OVERLAY}:ro \
  --bind /scratch/cl6707 \
  ${SIF} bash -lc 'cd /scratch/cl6707/Projects/emg/reward_posterior_tta/scripts && \
                   PYTHONPATH=. python adapt/reward_posterior.py'
```

- `--nv` exposes the NVIDIA GPU/driver into the container — **required** for GPU work.
- `--overlay ...:rw` to install/modify the env; `:ro` for runs (allows concurrent jobs to share it).
- `--bind` host paths you need (`$SCRATCH` is often auto-bound; bind explicitly to be safe).
- Match the image architecture to the compute node (ARM for `gh*` GPU nodes).

### Example `sbatch` script (container job)
```bash
#!/bin/bash
#SBATCH --job-name=rptta
#SBATCH --account=torch_pr_39_general
#SBATCH --partition=h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out

module purge
module load singularity-ce/4.3.3

SIF=/scratch/cl6707/containers/cuda-pytorch.sif
OVERLAY=/scratch/cl6707/containers/overlay-pytorch.ext3

singularity exec --nv --overlay ${OVERLAY}:ro --bind /scratch/cl6707 ${SIF} \
  bash -lc 'cd /scratch/cl6707/Projects/emg/reward_posterior_tta/scripts && \
            PYTHONPATH=. python decode_nbest.py ...'
```

> If you prefer no container, `module load anaconda3/2025.06` + a conda env on `$SCRATCH` also works;
> the Singularity+overlay route is the more reproducible/portable option NYU recommends for ML.
