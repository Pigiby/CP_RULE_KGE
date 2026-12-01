#!/bin/bash
# Train the KGE models on the transductive split, one (dataset, model) pair per array task.
#   task = dataset_index * 6 + model_index   ->  0-29
#   e.g. sbatch --array=18 train_models.slurm     wnrr / transe   (3*6 + 0)
# Download the configs first on the login node (compute nodes may have no internet):
#   python src/model_manager.py --split transductive --download-only
#SBATCH --job-name=kge
#SBATCH --account=ec12
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --array=0-29
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR"

module load Python/3.11.3-GCCcore-12.3.0
source venv/bin/activate

DATASETS=(fb15k fb15k-237 wn18 wnrr yago3-10)
MODELS=(transe rotate complex distmult conve rescal)
DATASET="${DATASETS[$((SLURM_ARRAY_TASK_ID / 6))]}"
MODEL="${MODELS[$((SLURM_ARRAY_TASK_ID % 6))]}"
echo "Task $SLURM_ARRAY_TASK_ID: $DATASET / $MODEL on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# yago3-10 has LibKGE hyper-parameters only for complex: model_manager.py skips the others
python -u src/model_manager.py --dataset "$DATASET" --model "$MODEL" --split transductive --device cuda
