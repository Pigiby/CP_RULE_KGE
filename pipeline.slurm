#!/bin/bash
# Whole pipeline for one dataset: rules -> models -> conformal -> diffused conformal (amie + anyburl).
#   task: 0 fb15k, 1 fb15k-237, 2 wn18, 3 wnrr, 4 yago3-10
# Every step skips what is already on disk. Download the pretrained models / configs first on the
# login node (compute nodes may have no internet):
#   python src/model_manager.py --split both --download-only
#SBATCH --job-name=pipeline
#SBATCH --account=ec12
#SBATCH --partition=accel_long
#SBATCH --gpus=1
#SBATCH --array=0-4
#SBATCH --time=7-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR"

module load Python/3.11.3-GCCcore-12.3.0 Java/17.0.6
source venv/bin/activate

DATASETS=(fb15k fb15k-237 wn18 wnrr yago3-10)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
echo "Task $SLURM_ARRAY_TASK_ID: $DATASET on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python -u src/pipeline.py --dataset "$DATASET" --device cuda "$@"
