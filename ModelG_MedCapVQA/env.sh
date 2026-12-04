# Cluster settings for MedCapVQA v2 (sourced by the job scripts).
MODEL_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export MODEL_DIR
# Reuse the V2 runner's settings (paths, conda env MedVQA_slurm, HF cache, ~/.hf_token) when this folder
# sits in MedCapVQA_V2/; otherwise set up the environment here.
for f in "$MODEL_DIR/../runner/cluster_env.sh" "${MEDCAP_CLUSTER_ENV:-}"; do
    if [ -n "$f" ] && [ -f "$f" ]; then source "$f"; FOUND=1; break; fi
done
if [ -z "${FOUND:-}" ]; then
    eval "$(/home/pereran/miniconda3/bin/conda shell.bash hook)"
    conda activate MedVQA_slurm
    export MEDCAP_DATASET=/scratch/svc_td_t_nlp/MNTP/dataset
    export HF_HOME=/scratch/svc_td_t_nlp/MNTP/cache/huggingface
    export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 WANDB_MODE=disabled
fi
# the captions of the best configuration: the folder's own copy (config.py uses the same file)
export MEDCAP_CAPTIONS="$MODEL_DIR/data/medgemma_captions_structured_combined_noplane.csv"
cd "$MODEL_DIR"
