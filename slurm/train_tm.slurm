#!/bin/bash
# Submit from this directory with: sbatch slurm/train_tm.slurm
# Output and training artifacts stay inside this release folder.
#SBATCH --job-name=den-tm-train
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
"${PYTHON:-python}" train_tm.py \
  --data ../data/ev10-rand_uniform.mat \
  --device cuda \
  --output-dir outputs/training_uniform
