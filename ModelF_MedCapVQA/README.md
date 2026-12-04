# MedCapVQA v2 (Model G, best configuration)

MedCapVQA is a caption-driven, two-stage medical VQA model:

- **Stage 1.** A MedGemma-4B-IT captioner, fine-tuned with QLoRA on ROCOv2, writes a caption for each image.
- **Stage 2 (this folder).** A BioBERT reasoner reads the caption and the question with separate transformer encoders. It links them with question-to-caption cross-attention and classifies the answer.

This folder holds the configuration that performed best in the revision experiments. The model code (`model.py`, `data_generator.py`, `utils.py`, the training functions in `train.py`) is unchanged from `Aquanet_Bio_LLM`. Only the configuration and the run scripts are new.

## Best configuration

| Setting | Value | Evidence |
|---|---|---|
| Captions | `medgemma_captions_structured_combined_noplane.csv`: the fine-tuned caption plus structured modality, organ system and normal/abnormal fields from the base MedGemma, with **no Plane field** | Caption check, test split: modality is stated correctly in 95.7% of captions (current captions: 92.5%), organ in 93.6% (83.2%). Plane is unchanged, with no contradictory plane statements added. The base model calls 80% of images "axial", so its Plane field is left out |
| BioBERT | **Top 2 of 12 layers** fine-tuned. Embeddings and layers 0–9 stay frozen for the whole run, with no later unfreezing | Layer sweep (14 settings × 3 seeds × 4 data configurations): best by validation accuracy in multiclass and multiclass_shared, within one SE of the best in multiclass_noabn. More than about 5 layers, or all layers plus embeddings, was worse |
| Epochs | At most 10, early stopping after 3 epochs without a better validation accuracy; the weights of the epoch with the best validation accuracy are tested | Same protocol as models A–F in the V2 runner |
| Unchanged | Learning rates (BioBERT 2e-5, rest 5e-5), AdamW, warm-up + cosine schedule, batch size 16, label smoothing 0.1 for multiclass, the architecture | |

Captions vs the original captions, in the layer sweep (paired over settings and seeds):
- Validation accuracy is about 2 points higher (multiclass_noabn p < 10⁻⁷; binary p = 0.001).
- Test accuracy is +0.5 to +0.9 points, which is not significant.
- In multiclass_noabn, organ (+1.2 points) and plane (+1.0 points) test accuracy rose significantly.

With 2 layers, the sweep's test accuracy was:
- multiclass: 0.554 ± 0.004
- multiclass_shared: 0.720 ± 0.005
- multiclass_noabn: 0.709 ± 0.006
- binary: 0.583 ± 0.021

## Files

| File | Purpose |
|---|---|
| `config.py` | The best configuration. `MEDCAP_TASK` chooses the data configuration (`binary`, `multiclass`, `multiclass_shared`, `multiclass_noabn`; default `multiclass_noabn`) |
| `run_medcapvqa.py` | Trains on the official training file, chooses the epoch on the validation file, then tests once on the test file. Writes metrics for all questions and for each question type |
| `predict.py` | Answers for new questions (`Image_ID\|Question`) from a trained checkpoint |
| `summarize.py` | Mean ± SE over seeds for every data configuration and question type |
| `env.sh`, `train.sbatch`, `submit.sh` | Slurm jobs |
| `model.py`, `data_generator.py`, `utils.py`, `train.py` | Model code from `Aquanet_Bio_LLM`, unchanged. `python train.py` now runs `run_medcapvqa.py`; its old entry point re-split train + validation and had no test set |

## Inputs

- **Splits:** the official files in `<dataset>/splits_official/<configuration>/` (with the `*_types.csv` question-type files, used only for per-type test scores, and the `answers_dict_*.json` class lists).
- **Captions:** `data/medgemma_captions_structured_combined_noplane.csv` in this folder, copied by `../runner/setup.sh`.
- **BioBERT:** `dmis-lab/biobert-base-cased-v1.2`, from the Hugging Face cache.

## The MedCapVQA_V2 cycle

In the V2 cycle, Model G is trained by the shared runner (`../runner`) together with Models A–F:
- the same AdamW optimiser, learning rates (5e-5, and 2e-5 for the two fine-tuned BioBERT layers), warm-up + cosine schedule, batch size 16 and loss;
- the four data configurations, data sizes 0.1–1.0 and 10 runs at every size.

See `../README.md`. The runner reads this folder's `config.py`, `model.py`, `data_generator.py` and `train.py`.

## Standalone use (full training set, a few seeds)

`run_medcapvqa.py` trains G on its own with the values in `config.py`: train on the training file, choose the epoch on the validation file, test once.

```bash
cd /scratch/svc_td_t_nlp/MNTP/MedCapVQA_V2/ModelG_MedCapVQA
sed -i 's/\r$//' *.sh *.sbatch && chmod +x submit.sh
./submit.sh --smoke                      # 2 epochs on 200 questions per configuration
./submit.sh                              # 4 configurations x 3 seeds, then results/summary.md
```

Outputs per seed are in `results/<configuration>/seed_<n>/`:
- `best_model.pt`, `history.csv`;
- `test_metrics.json` and `test_metrics_by_type.csv`;
- `test_predictions.csv` and `answers_dict_used.json`.

## Predicting

```bash
python predict.py --checkpoint results/multiclass_noabn/seed_1/best_model.pt \
                  --questions my_questions.csv --out my_predictions.csv
```

`my_questions.csv` is pipe-separated with `Image_ID|Question`. With an `Answer` column, the accuracy is printed too.
