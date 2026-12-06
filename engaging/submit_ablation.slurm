#!/bin/bash
#SBATCH --job-name=dp_ablation
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%u/%x_%j.out
#SBATCH --error=logs/%u/%x_%j.err

set -euo pipefail

# Submit from the repository root.
# mkdir -p "logs/$(id -un)" && sbatch engaging/submit_ablation.slurm
# Optional arguments: input, output, config, records, previous ablation (oversampling only).
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root}"
umask 077

INPUT="${1:-results/regularization/main/results.csv}"
DEFAULT_OUTPUT=results/regularization/prevalence_reweighting
if [[ -n "${5:-}" ]]; then
    DEFAULT_OUTPUT=results/regularization/prevalence_oversampling
fi
OUTPUT="${2:-$DEFAULT_OUTPUT}"
CONFIG="${3:-configs/regularization_tuned.json}"
WORKERS="${SLURM_CPUS_PER_TASK:?Request CPUs with --cpus-per-task}"
PYTHON="${DP_SHIFT_VENV:-.venv}/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment not found at $PYTHON. Set DP_SHIFT_VENV to a cluster virtual environment."
    exit 1
fi
if [[ ! -r "$CONFIG" ]]; then
    echo "Cannot read config: $CONFIG"
    exit 1
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

args=(--input "$INPUT" --output "$OUTPUT" --config "$CONFIG" --workers "$WORKERS")
if [[ -n "${4:-}" ]]; then
    args+=(--records "$4")
fi

if [[ -n "${5:-}" ]]; then
    args+=(--oversampling-from "$5")
fi

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date) with $WORKERS CPU workers"
echo "Input: $INPUT"
echo "Config: $CONFIG"
echo "Output: $OUTPUT"

srun --ntasks=1 --cpus-per-task="$WORKERS" "$PYTHON" -u -m dp_shift ablation "${args[@]}"

echo "Ablation finished at $(date)"
