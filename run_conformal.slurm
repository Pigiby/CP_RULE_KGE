#!/bin/bash
# Conformal prediction (APS, 1 - p) on every model of one dataset, both splits.
#   task: 0 fb15k, 1 fb15k-237, 2 wn18, 3 wnrr, 4 yago3-10
# Models without a pretrained checkpoint or a finished training run are skipped.
#SBATCH --job-name=conformal
#SBATCH --account=ec12
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --array=0-4
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR"

module load Python/3.11.3-GCCcore-12.3.0
source venv/bin/activate

DATASETS=(fb15k fb15k-237 wn18 wnrr yago3-10)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
echo "Task $SLURM_ARRAY_TASK_ID: $DATASET on $(hostname)"

python -u src/conformal.py --dataset "$DATASET" --device cuda
