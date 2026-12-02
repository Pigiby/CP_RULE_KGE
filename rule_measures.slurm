#!/bin/bash
# evc / exc of every evidence position of the rules (src/rule_measures.py), one task per dataset,
# both learners. Run it after the rules exist and before the diffusion step: the pipeline tasks of
# one dataset then read the cache rules/original_split/<dataset>/measures/<learner>_measures.csv
# instead of all computing it at the same time.
#   sbatch rule_measures.slurm                       every dataset
#   sbatch --array=2,3 rule_measures.slurm           wn18 and wnrr
#   task: 0 fb15k, 1 fb15k-237, 2 wn18, 3 wnrr, 4 yago3-10
#SBATCH --job-name=measures
#SBATCH --account=ec12
#SBATCH --partition=normal
#SBATCH --array=0-4
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR"

module load Python/3.11.3-GCCcore-12.3.0 Java/17.0.6
source venv/bin/activate

DATASETS=(fb15k fb15k-237 wn18 wnrr yago3-10)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
echo "Task $SLURM_ARRAY_TASK_ID: $DATASET on $(hostname)"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

python -u src/rule_measures.py --dataset "$DATASET" --split original "$@"
