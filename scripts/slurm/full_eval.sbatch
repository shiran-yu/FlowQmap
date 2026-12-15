#!/bin/bash
# Full evaluation. Add your account and partition when submitting:
#   sbatch --account=<account> --partition=<partition> scripts/slurm/full_eval.sbatch
#SBATCH --job-name=full_eval
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
mkdir -p outputs
uv run python reconstruct.py --R 8 4 --subjects all --weights_dir weights --data_root data --output_dir outputs
