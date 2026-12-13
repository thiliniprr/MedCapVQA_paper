# MedCapVQA: Caption-Mediated Explainable Medical Visual Question Answering

Code for the paper's model (MedCapVQA) and the six baselines, trained with one shared setup on VQA-Med 2019.

MedCapVQA works in two stages:
1. A MedGemma-4B-IT captioner, fine-tuned with QLoRA on ROCOv2, writes a caption for each image.
2. A BioBERT reasoner answers the question from the caption and the question alone.

Try the MedCapVQA Model here https://itc-nlp-medvx.rd.tuni.fi/medcap/

## Models

Letters are as in the paper.

| Model | Folder | Inputs |
|---|---|---|
| A. Base architecture | `ModelA` | VGG-19 + FastText, BiLSTMs |
| B. Partially domain adapted | `ModelB` | VGG-19 + BioBERT, BiLSTMs |
| C. Fully domain adapted | `ModelC` | Med3D + BioBERT, BiLSTMs |
| D. Domain-adapted self-attention | `ModelD` | Med3D + BioBERT, cross-modal attention |
| E. Vision Transformer | `ModelE` | ViT-B/16 (fine-tuned) + BioBERT, cross-attention |
| **F. MedCapVQA** | `ModelF_MedCapVQA/MedCapVQA` (reasoner), `ModelF_MedCapVQA/Medgemma_ROCOV2` (captioner) | caption + question |
| G. Frozen VLM | `ModelG` | frozen Qwen2-VL-2B-Instruct features + classifier |

All models are trained by one runner (`runner/`):
- **Optimiser and schedule:** AdamW (weight decay 1e-4), learning rate 5e-5, and 2e-5 for fine-tuned pretrained layers. 10% warm-up, then cosine decay. Gradients are clipped at 1.0.
- **Batch and epochs:** batch size 16, 30 epochs. The weights of the epoch with the best validation accuracy are tested.
- **Loss:** binary cross-entropy for binary questions; cross-entropy with label smoothing 0.1 for multiclass questions.

## Installation

```bash
pip install -r requirements.txt          # after installing PyTorch for your CUDA version
huggingface-cli login                    # MedGemma is gated: accept its terms on huggingface.co first
```

- **GPU:** one GPU is enough. The MedGemma and Qwen2-VL steps load the models in 4-bit (MedGemma) or fp16 (Qwen2-VL).
- **Model downloads:** BioBERT, ViT, VGG-19, Qwen2-VL and MedGemma are downloaded from the Hugging Face Hub or torchvision on first use.

## Data

1. **Images.** Download VQA-Med 2019 (ImageCLEF 2019) and put all training, validation and test images in one folder, `dataset/Images/<Image_ID>.jpg`. Set `MEDCAP_DATASET` if the dataset folder is elsewhere (default: `./dataset`).
2. **Question files.** Write the official question–answer pairs as three files in `dataset/`:
   - `All_QA_Pairs_train_with_type.csv`, `All_QA_Pairs_val_with_type.csv`, `VQAMed2019_Test_with_type.csv`;
   - columns `Image_ID|Question_Type|Question|Answer`, pipe- or comma-separated;
   - `Question_Type` is one of `modality`, `plane`, `organ`, `abnormality`. In the official release it is the category file a question comes from (training and validation) or the `Category` column (test).
3. **Split files.** Build the four data configurations:
   ```bash
   cd runner
   for c in binary multiclass multiclass_shared multiclass_noabn; do python prepare_splits.py $c; done
   ```
   This writes `dataset/splits_official/<configuration>/`: the split files, the question types, and the answer classes of each multiclass configuration.

| Configuration | Train / val / test questions | Content |
|---|---|---|
| `binary` | 1,294 / 202 / 64 | all yes/no questions |
| `multiclass` | 12,792 / 2,000 / 500 | all four question types; every answer is a class |
| `multiclass_shared` | 9,625 / 1,530 / 398 | only answers that occur in train, validation and test |
| `multiclass_noabn` | 9,710 / 1,523 / 386 | without the open abnormality questions |

## Model inputs (once)

All commands run in `runner/`.

| Model | Input | Command |
|---|---|---|
| A | VGG-19 image features + FastText vectors | Put `wiki-news-300d-1M.vec` (fastText, [download](https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip)) in `ModelA/`. Then: `python generate_features.py --model A` |
| B | VGG-19 + BioBERT question features | `python generate_features.py --model B --task <configuration>` |
| C, D | Med3D + BioBERT question features | `python generate_features.py prefetch` (downloads the Med3D weights), then `python generate_features.py --model C --task <configuration>` |
| E | ViT pixel tensors + BioBERT question features | `python generate_features.py --model E --task <configuration>` |
| G | Qwen2-VL features (cached by the runner) | `python run_<configuration>.py --model G --prepare-only` |
| F | Captions | see [Captions](#captions-model-f) |

Notes:
- B–E share the BioBERT question features of a configuration, so `--task` is needed once per configuration.
- `python verify_features.py` checks the features against the split files.

### Captions (Model F)

MedCapVQA reads `ModelF_MedCapVQA/MedCapVQA/data/medgemma_captions_structured_combined_noplane.csv`, with columns `Image_ID, Caption`. Each caption has two parts:
- short structured fields written by the base MedGemma;
- the fine-tuned caption.

The file used in the paper is in that folder. To make it again, use the fine-tuned captioner: the shared pretrained one (see [Pretrained models](#pretrained-models)) or one you trained (see [Training the captioner](#training-the-captioner)).

```bash
python generate_captions.py --checkpoint <captioner>/best_model --image-dir ../dataset/Images \
       --out ../dataset/medgemma_captions_new.csv
python generate_structured_captions.py --images-from ../dataset/medgemma_captions_new.csv \
       --image-dir ../dataset/Images --out ../dataset/medgemma_captions_structured.csv
cp ../dataset/medgemma_captions_structured_combined_noplane.csv ../ModelF_MedCapVQA/MedCapVQA/data/
```

## Training on the full training set

Every model is trained on each configuration as in the paper: 100% of the training data, 30 epochs, and the best validation epoch saved and tested.

```bash
cd runner
COMMON="--runs 1 --sizes 1.0 --full-size-runs 1 --max-epochs 30 --patience 30 --save-best"
for m in A B C D E G; do
  python run_binary.py --model $m $COMMON
  for c in multiclass multiclass_shared multiclass_noabn; do python run_$c.py --model $m $COMMON; done
done
python run_binary.py --model F $COMMON --bert-trainable-layers 0       # MedCapVQA: BioBERT frozen for yes/no
for c in multiclass multiclass_shared multiclass_noabn; do
  python run_$c.py --model F $COMMON --bert-trainable-layers 2           # top 2 BioBERT layers fine-tuned
done
```

Each run writes to `results/<configuration>/<MODEL>/`:

| Path | Content |
|---|---|
| `checkpoints/run_01_size_100.pt` | best-validation weights |
| `run_01.csv` | test accuracy, precision, recall, F1, AUC |
| `per_category/` | test scores per question type |
| `history/` | training and validation accuracy per epoch |
| `predictions/` | test predictions per question |

**Learning curves.** The defaults (`--runs 1-10`, sizes 10%–100%) give the paper's learning curves.

### Training the captioner

```bash
cd ModelF_MedCapVQA/Medgemma_ROCOV2
python train.py
```

This command:
- downloads ROCOv2 from the Hugging Face Hub (`eltorio/ROCOv2`);
- caches the MedGemma image embeddings (first run only);
- trains the projector and LoRA adapter, saving them to `outputs_medgemma_finetuned/best_model_all/`.

The settings are in `config.py`: batch 32 × 32 accumulation steps, learning rate 2e-4, 15 epochs. For a smaller GPU, lower `batch_size` and raise `gradient_accumulation_steps` accordingly.

## Pretrained models

The best model of each model and configuration is shared in [MedCapVQA_Models](https://tuni-my.sharepoint.com/:f:/g/personal/nadeesha_perera_tuni_fi/IgCMl2JK6wqjTKSjIi-PBs-qAcWKcr4gsUIW_XxiN1FLZq0?e=KwFQAU):

```
MedCapVQA_Models/Model<X>/best_models/<configuration>.pt     X = A ... G; configuration = binary, multiclass, ...
MedCapVQA_Models/Medgemma/best_model/                        captioner: lm_adapter/, projector.pt, model_config.json
```

### Evaluating on the VQA-Med test set

You need the data and the model inputs above:
- A–E: the features;
- G: `--prepare-only`;
- F: the caption file.

Then:

```bash
cd runner
python evaluate_saved.py --task multiclass_noabn --model F \
       --checkpoint <path>/best_models/multiclass_noabn.pt --splits test
```

The command writes `results/eval/<configuration>/<MODEL>/eval/`:
- `test_predictions.csv`;
- `metrics.csv` (accuracy, precision, recall, F1 and AUC, for all questions and per question type).

The model letter is recognised from the checkpoint contents, so checkpoints saved with the earlier internal letters (G = MedCapVQA, F = frozen VLM) also load.

### Answering your own questions with MedCapVQA

1. Caption your images with the shared captioner.
2. Add the structured fields (see [Captions](#captions-model-f)).
3. Answer a pipe-separated question file:

```bash
cd runner
python generate_captions.py --checkpoint <path>/Medgemma/best_model --image-dir my_images \
       --out my_captions.csv
python generate_structured_captions.py --images-from my_captions.csv --image-dir my_images \
       --out my_structured.csv                                   # -> my_structured_combined_noplane.csv
python predict_medcapvqa.py --checkpoint <path>/best_models/multiclass_noabn.pt \
       --questions my_questions.csv --captions-file my_structured_combined_noplane.csv --out my_answers.csv
```

- **Question file:** `my_questions.csv` has the columns `Image_ID|Question` and, optionally, `Answer`.
- **Answers:** a multiclass model answers with one of the answers of its training configuration. It reads them from `dataset/splits_official/<configuration>/answers_dict_*.json`, or from `--classes-file`.
- **Captions:** the predicted answer depends only on the caption, which is written next to each answer.
