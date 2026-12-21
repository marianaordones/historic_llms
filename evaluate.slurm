#!/bin/bash
#SBATCH --job-name=psycho-eval
#SBATCH --partition=high_performance
#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -eo pipefail
HIST_REQS="$SLURM_SUBMIT_DIR/requirements-eval.txt"
source "$SLURM_SUBMIT_DIR/environment.sh"
srun "$PY" -u evaluate.py "$@"
