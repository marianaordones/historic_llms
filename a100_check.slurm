#!/usr/bin/env bash
#SBATCH --job-name=a100_check
#SBATCH --partition=high_performance
#SBATCH --qos=high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --mem=42G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -Eeuo pipefail
source "${SLURM_SUBMIT_DIR:?}/environment.sh"
nvidia-smi
"$PY" -u preflight.py
