#!/bin/bash
# MedCapVQA v2 (best configuration) on the official train / validation / test files.
#
#   ./submit.sh --smoke                 # every data configuration, 2 epochs on 200 questions
#   ./submit.sh                         # all 4 data configurations x SEEDS seeds (default 3) -> summary
#   ./submit.sh multiclass_noabn        # one configuration (or a list)
#   SEEDS=5 ./submit.sh
#
# Results: results/<task>/seed_<n>/ and results/summary.md (+ .csv)
PARTITION=${PARTITION:-small}
GPU_REQUEST=${GPU_REQUEST:---gres=gpu:rtxpro6000:1}
MAIL=${MAIL:-nadeesha.perera@tuni.fi}
SEEDS=${SEEDS:-3}
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
set +eu; source ./env.sh > /dev/null; set -eu
[ -s "$MEDCAP_CAPTIONS" ] || { echo "ERROR: caption file $MEDCAP_CAPTIONS not found (run ../runner/setup.sh first)"; exit 1; }
COMMON=(--partition="$PARTITION" $GPU_REQUEST --mail-type=END,FAIL --mail-user="$MAIL")
SMOKE=0; TASKS=()
for a in "$@"; do
    case "$a" in
        --smoke) SMOKE=1 ;;
        binary|multiclass|multiclass_shared|multiclass_noabn) TASKS+=("$a") ;;
        *) echo "unknown argument $a"; exit 1 ;;
    esac
done
[ ${#TASKS[@]} -gt 0 ] || TASKS=(binary multiclass multiclass_shared multiclass_noabn)
JOBS=()
for T in "${TASKS[@]}"; do
    if [ $SMOKE = 1 ]; then
        J=$(sbatch --parsable "${COMMON[@]}" --time=01:00:00 --array=0 \
            --export=ALL,TASK=$T,RESULTS=results_smoke,RUN_ARGS="--epochs 2 --limit 200" train.sbatch)
        echo "$T smoke test: $J  -> results_smoke/$T/seed_1/test_metrics.json"
    else
        J=$(sbatch --parsable "${COMMON[@]}" --array=0-$((SEEDS - 1)) --export=ALL,TASK=$T train.sbatch)
        echo "$T: $SEEDS seeds, job $J"
    fi
    JOBS+=("$J")
done
[ $SMOKE = 1 ] && exit 0
S=$(sbatch --parsable --partition="$PARTITION" --time=00:30:00 --dependency=afterany:$(IFS=:; echo "${JOBS[*]}") \
    -o logs/summary_%j.out --wrap "source ./env.sh; python summarize.py --results results")
echo "Summary job $S -> results/summary.md"
