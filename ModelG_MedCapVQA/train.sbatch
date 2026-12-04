#!/bin/bash
#SBATCH --job-name=medcapvqa_v2
#SBATCH --output=logs/train_%x_%A_%a.out
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#
# MedCapVQA v2, one seed of one data configuration: train, choose the epoch on validation, test.
# TASK (binary | multiclass | multiclass_shared | multiclass_noabn); seed = array task id + 1.
# Extra arguments for run_medcapvqa.py in RUN_ARGS (e.g. "--epochs 2 --limit 200" for the smoke test).
set -u
source "${SLURM_SUBMIT_DIR:-.}/env.sh"
SEED=$((${SLURM_ARRAY_TASK_ID:-0} + 1))
export MEDCAP_TASK=${TASK:?set TASK}
echo "MedCapVQA v2: $MEDCAP_TASK, seed $SEED, captions $MEDCAP_CAPTIONS, on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python run_medcapvqa.py --seed "$SEED" --out "${RESULTS:-results}/$MEDCAP_TASK/seed_$SEED" ${RUN_ARGS:-}
