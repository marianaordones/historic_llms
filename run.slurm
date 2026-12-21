#!/usr/bin/env bash
#SBATCH --job-name=psychohistory
#SBATCH --partition=high_performance
#SBATCH --qos=high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A100:1
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -Eeuo pipefail
source "${SLURM_SUBMIT_DIR:?}/environment.sh"
nvidia-smi
"$PY" -u preflight.py
srun "$PY" -u forecast.py --shards "${SLURM_ARRAY_TASK_COUNT:-1}" --rank "${SLURM_ARRAY_TASK_ID:-0}" "$@"
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" && $# -eq 0 ]]; then
    srun "$PY" -u evaluate.py
fi
