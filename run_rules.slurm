cat > run_rules.slurm <<'EOF'
#!/bin/bash
#SBATCH --job-name=rules
#SBATCH --account=ec12
#SBATCH --array=0-4
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.out

set -e
cd "$SLURM_SUBMIT_DIR"

module load Python/3.11.3-GCCcore-12.3.0 Java/17.0.6
source venv/bin/activate

DATASETS=(fb15k fb15k-237 wn18 wnrr yago3-10)
DATASET="${DATASETS[$SLURM_ARRAY_TASK_ID]}"
echo "Task $SLURM_ARRAY_TASK_ID: $DATASET on $(hostname)"

for LEARNER in amie anyburl; do
    echo "=============== $DATASET / $LEARNER ==============="
    python src/rule_learner.py --dataset "$DATASET" --learner "$LEARNER"
done
EOF
cat run_rules.slurm        # controlla che sia tutto