#!/bin/bash
# Whole pipeline for one (dataset, model): rules -> models -> conformal -> diffused conformal (amie + anyburl),
# on the splits of configs/pipeline.json (now only original; --split transductive for the other).
#   task = 6 * dataset + model
#   dataset: 0 fb15k, 1 fb15k-237, 2 wn18, 3 wnrr, 4 yago3-10
#   model:   0 transe, 1 rotate, 2 complex, 3 distmult, 4 conve, 5 rescal   (yago3-10: only complex = task 26)
# e.g. --array=18-23 = every model on wnrr, --array=2,8,14,20,26 = complex on every dataset.
#   sbatch pipeline.slurm                                   everything (rules already mined: they are reused)
#   sbatch --array=18-23 pipeline.slurm --split original    extra arguments go to src/pipeline.py
# If the rules are missing, mine them first (run_rules.slurm): tasks of the same dataset run in
# parallel and must not mine the same rules files at the same time.
# A task trains its transductive model if no finished run exists (FINISHED marker in the run folder),
# then runs conformal and diffusion; finished results are skipped, so a resubmitted task continues.
# CPU only (normal partition, max 5 days): the models are pretrained / already trained. To train on the
# transductive split use a GPU: sbatch --partition=accel_long --gpus=1 pipeline.slurm --split transductive --device cuda
# Every step skips what is already on disk. Download the pretrained models / configs first on the
# login node (compute nodes may have no internet):
#   python src/model_manager.py --split both --download-only
#SBATCH --job-name=pipeline
#SBATCH --account=ec12
#SBATCH --partition=normal
#SBATCH --array=0-23,26
#SBATCH --time=5-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR"

module load Python/3.11.3-GCCcore-12.3.0 Java/17.0.6
source venv/bin/activate

DATASETS=(fb15k fb15k-237 wn18 wnrr yago3-10)
MODELS=(transe rotate complex distmult conve rescal)
DATASET="${DATASETS[$((SLURM_ARRAY_TASK_ID / 6))]}"
MODEL="${MODELS[$((SLURM_ARRAY_TASK_ID % 6))]}"
echo "Task $SLURM_ARRAY_TASK_ID: $DATASET / $MODEL on $(hostname)"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

python -u src/pipeline.py --dataset "$DATASET" --model "$MODEL" --device cpu "$@"
