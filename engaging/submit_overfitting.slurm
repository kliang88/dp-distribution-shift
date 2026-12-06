#!/bin/bash
#SBATCH --job-name=dp_overfitting
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=10G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%u/%x_%j.out
#SBATCH --error=logs/%u/%x_%j.err

set -euo pipefail

# Submit from the repository root.
# mkdir -p "logs/$(id -un)" && sbatch engaging/submit_overfitting.slurm
# Optional arguments are the input, output, config, records, and repeat count.
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root}"
umask 077

INPUT="${1:-results/final}"
OUTPUT="${2:-results/$(id -un)/overfitting_${SLURM_JOB_ID:?Missing Slurm job ID}}"
CONFIG="${3:-configs/regularization_tuned.json}"
REPEATS="${5:-5}"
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

args=(--input "$INPUT" --output "$OUTPUT" --config "$CONFIG" --repeats "$REPEATS" --workers "$WORKERS")
if [[ -n "${4:-}" ]]; then
    args+=(--records "$4")
fi

echo "Job $SLURM_JOB_ID started on $(hostname) at $(date) with $WORKERS CPU workers"
echo "Input: $INPUT"
echo "Config: $CONFIG"
echo "Output: $OUTPUT"

srun --ntasks=1 --cpus-per-task="$WORKERS" "$PYTHON" -u -m dp_shift overfitting "${args[@]}"

echo "Overfitting diagnostic finished at $(date)"
