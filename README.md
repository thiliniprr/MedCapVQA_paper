# MedCapVQA_V2: clean training cycle of Models A–G

This cycle retrains every model with one shared training setup, on the four data configurations, at ten data sizes with ten runs each. The reviewer analyses then run on the new MedCapVQA (Model G). Model H is not part of this cycle.

On the cluster the code and results live in `/scratch/svc_td_t_nlp/MNTP/MedCapVQA_V2`. The dataset stays in `/scratch/svc_td_t_nlp/MNTP/dataset`: `Images/`, `splits_official/` and the precomputed features the models share (`runner_core.FEATURE_DIRS`):

| Features | Folder in the dataset | Used by |
|---|---|---|
| VGG-19 | `features/all/` | A, B |
| Med3D | `3DmedFeatures518/` | C, D |
| ViT pixel tensors | `MedViT_Image_Features/` | E |
| BioBERT questions | `precomputedtext_<config>_official/` | B–E |
| Qwen2-VL cache | `vlm_features_<config>_official/` | F |

```
MedCapVQA_V2/
  ModelA/            AquaNet: VGG-19 + FastText, BiLSTMs             wiki-news-300d-1M.vec
  ModelB/            AquaNet-Bio: VGG-19 + BioBERT, BiLSTMs
  ModelC/            AquaNet-MedRes: Med3D + BioBERT, BiLSTMs
  ModelD/            AquaNet-Att: Med3D + BioBERT, attention
  ModelE/            AquaNet-ViT: ViT-B/16 (fine-tuned) + BioBERT
  ModelF/            frozen Qwen2-VL-2B features + classifier
  ModelG_MedCapVQA/  MedCapVQA: combined no-Plane MedGemma captions + BioBERT reasoner (top 2 layers)   data/ (captions)
  Medgemma/          the fine-tuned MedGemma captioner (used by reviewer item 5a)
  runner/            training of all models (runner_core.py), features, jobs, merging and plots
  reviewer_analyses/ reviewer items 4, 5a–5d, 7, 8, 9
  results/           written by the jobs
```

## The shared setup

| | All models, all data configurations |
|---|---|
| Inputs | The image (or, for G, its caption) and the question. No model receives the question type (modality, plane, organ, abnormality). The type is used only to score the test set per type |
| Optimiser | AdamW, weight decay 1e-4. Learning rate 5e-5. The pretrained layers that are fine-tuned get 2e-5: E's ViT and G's top 2 BioBERT layers. A–D and F have no fine-tuned pretrained layers |
| Schedule | Linear warm-up over the first 10% of the steps, then cosine decay to 1%, over the 10-epoch budget, stepped per batch. Gradients clipped at norm 1.0 |
| Batch size | 16 |
| Loss | Binary: binary cross-entropy. Multiclass: cross-entropy with label smoothing 0.1 |
| Epochs | At most 10. After every epoch the model is scored on the whole validation set. Early stopping after 3 epochs without a better validation accuracy. The weights of the epoch with the best validation accuracy are tested. The training and validation accuracy of every epoch are kept (`history/`) |
| Data | The official VQA-Med 2019 train / validation / test files of `binary`, `multiclass`, `multiclass_shared`, `multiclass_noabn` |
| Sizes and runs | Data sizes 0.1, 0.2, … 1.0, with **10 runs at every size, 1.0 included**. Below 1.0 each run uses a different random subset of the training images, the same subset for every model. At 1.0 the runs differ in their seed |
| Test metrics | Accuracy, precision, recall, F1, ROC AUC (binary: positive class "yes"; multiclass: macro, with weighted averages too). Reported for all questions and per question type (modality, plane, organ, abnormality, modality+plane+organ). ROC scores are kept |

### What changed in each model folder

Only the files each model needs were transferred:
- **A–E:** `config.py`, `model.py`, `data_generator.py`, and `utils.py` where it is used.
- **F:** `config.py`, `model.py`, `data_generator.py`.
- **G:** the MedCapVQA v2 folder.

The models' own optimisers, schedulers and training loops are no longer used: the runner applies the shared setup to all of them. The changes:

| Model | Change |
|---|---|
| All | `config.py` holds only the architecture and the input paths. The precomputed features are read from the shared feature folders in the dataset (table above). The runner sets the split files, the class count and the training settings |
| A | Batch-capable model and loader. The original only worked with batch size 1: its image LSTM ran across the batch, and the questions were not padded. With batch size 1 the new code gives the same output as the original |
| B–E | Question features are read from the folder of the data configuration and checked against its split files by `verify_features.py` (BioBERT re-encoding of a sample), which catches features made for another split. Rows without features are skipped and reported |
| E | Skipped rows no longer crash (an undefined variable in the original). Unknown answers are skipped instead of silently becoming class 0 |
| F | The cached features are standardised with the training-split mean and SD before the classifier. The raw pooled vectors have a few very large dimensions, which left the binary classifier at chance in the previous cycle. Set `standardize_features: False` in `ModelF/config.py` to switch this off |
| G | The best configuration: combined no-Plane captions (a copy in `data/`) and the top 2 BioBERT layers fine-tuned |
| A–D, F | The classifier sizes are as before: binary 256/128 (F 512/256), multiclass 1024/1024. E keeps 512/256 |

## Running (on the cluster)

Upload this folder to `/scratch/svc_td_t_nlp/MNTP/MedCapVQA_V2/` and put the Medgemma folder in `MedCapVQA_V2/Medgemma/`. Then, on the login node:

```bash
cd /scratch/svc_td_t_nlp/MNTP/MedCapVQA_V2
find . -name "*.sh" -o -name "*.sbatch" | xargs sed -i 's/\r$//'
chmod +x runner/*.sh reviewer_analyses/*.sh ModelG_MedCapVQA/*.sh
cd runner
./setup.sh                                  # 1) copy FastText, Med3D weights, G's captions; check the splits
python verify_features.py                   # 2) check the shared features in the dataset against the split files
                                            #    (BioBERT re-encoding); last line: All checked features match
../reviewer_analyses/setup_reviewer_env.sh  # 3) reviewer conda environment medreviewer + the medical-metric models (CPU job)
../reviewer_analyses/prefetch.sh            #    reviewer models and data (small; or sbatch prefetch.sbatch)
python check_training.py --no-training      #    after it: "Reviewer inputs: in place"
./submit_all.sh --smoke                     # 4) one GPU job per model, its four configurations at once
grep -h "SMOKE" logs/train_v2_train_*.out   #    all 28 lines should say PASS
./submit_all.sh --train                     # 5) training -> merge + plots -> check -> reviewer analyses
```

`--train` queues everything that follows:
1. the training of every model on every configuration;
2. `merge.sbatch` after all of it: merged tables, plots and learning curves;
3. `after_training.sbatch` after the merge. It runs `check_training.py`, which checks:
   - every model, configuration, run and data size has its run, per-type, prediction and score files;
   - the merged tables and the learning curves exist;
   - the reviewer inputs are in place: G's captions, the MedGemma captioner, the cached models, NLTK data and the ROCOv2 export.

   Only if everything is there does it submit `reviewer_analyses/submit_reviewer.sh`. Otherwise its log (`logs/after_training_<job>.out`) lists what is missing and nothing is submitted. Resubmit the failed training jobs (finished sizes are skipped), then run `sbatch merge.sbatch` and `sbatch after_training.sbatch`.

To regenerate missing or mismatched features (into the same dataset folders): `python generate_features.py prefetch`, then `./submit_all.sh --features`. `NO_REVIEWER=1 ./submit_all.sh --train` trains without the reviewer step. You can also give a subset, for example `./submit_all.sh --train G multiclass_noabn`.

### GPU use

One run of these models uses a small part of an RTX PRO 6000 (96 GB): about 2–12 GB of GPU memory and far from full compute. So every GPU job runs several runs at once, each in its own process with its own share of the job's CPUs:

| Model | Runs per GPU job | GPU jobs per configuration | Host memory per job |
|---|---|---|---|
| A, B, C, D, F | 10 | 1 | 66–116 GB |
| E (ViT fine-tuning), G (BioBERT) | 5 | 2 | 86 GB, 46 GB |

That is 36 GPU jobs instead of 280, and the reviewer runs go 5 per job (28 jobs instead of 140). Other settings that make the jobs lighter:
- matrix products use TF32 tensor cores (`allow_tf32`), and cuDNN autotunes the LSTMs;
- B–E keep their question features in memory as float16, as they are stored on disk;
- A keeps the FastText vectors as float32 arrays, loaded once per process.

The values the models compute are unchanged. Change the packing with `PACK_E=3 GBRUN_E=16 ./submit_all.sh --train`. Each run writes its own log to `runner/logs/runs/`, and each job log records GPU utilisation every 5 minutes.

A job that hits the 24-hour limit can be resubmitted: finished sizes are skipped. E (ViT fine-tuning) is the slowest model.

**Disk:** the features are not copied: every model reads them from the dataset folder, so the cycle needs no extra space for them. Keep those folders until the cycle and the reviewer analyses are finished.

The reviewer analyses can also be submitted by hand: `cd ../reviewer_analyses && ./submit_reviewer.sh` (`--smoke` for a quick check).

## Results

| Path | Content |
|---|---|
| `results/<config>/<MODEL>/run_XX.csv` | One row per data size: subset size, best epoch, train / validation accuracy at that epoch, test metrics |
| `results/<config>/<MODEL>/per_category/run_XX.csv` | Test metrics per question type |
| `results/<config>/<MODEL>/history/`, `predictions/`, `scores/` | Per-epoch curves, per-question predictions, ROC scores |
| `results/<config>/<MODEL>_<config>_results.csv`, `summary_*` | Merged runs and mean ± SE per size (`merge_results.py`) |
| `results/<config>/plots/` | Training curves and ROC curves per model and for all models |
| `results/learning_curves/` | Data size vs training, validation and test accuracy, all models, mean ± SE over 10 runs |
| `results/reviewer/` | Reviewer analyses (see `reviewer_analyses/README.md`), including `rocov2_caption_eval/judge/judge_input.csv`, the ROCOv2 captions for the hallucination / omission judging (upload it; the judgements come back as `judge_<system>.jsonl`, then `caption_judge.py --score-only`) |
