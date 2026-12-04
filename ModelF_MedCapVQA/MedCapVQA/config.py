"""
MedCapVQA (Model F in the paper): the configuration used in the paper.

  Captions     medgemma_captions_structured_combined_noplane.csv: the fine-tuned MedGemma caption
               (ROCOv2 QLoRA captioner) + structured modality / organ system / normal-abnormal fields
               from the base MedGemma, without the Plane field (caption check: modality 95.7 %,
               organ 93.6 % correct on the test split; no contradictory plane statements)
  BioBERT      top 2 of the 12 layers fine-tuned, embeddings and layers 0-9 frozen, for the whole
               run (no later unfreezing). Layer sweep, 4 data configurations x 14 settings x 3 seeds:
               best or within one SE of the best by validation accuracy
  Training     set by the runner (../../runner): 30 epochs, the weights of the epoch with the best
               validation accuracy are tested (as models A-E and G); for binary questions the paper
               keeps BioBERT frozen (--bert-trainable-layers 0)
  Unchanged    model architecture, learning rates (BioBERT 2e-5, rest 5e-5), AdamW, warm-up + cosine
               schedule, batch size 16, label smoothing 0.1 (multiclass)

Data: the official VQA-Med 2019 train / validation / test files, prepared by prepare_splits.py in
the runner folders (splits_official/). Choose the data configuration with MEDCAP_TASK:
  binary | multiclass | multiclass_shared | multiclass_noabn      (default multiclass_noabn)
"""
import json
import os

TASK = os.environ.get('MEDCAP_TASK', 'multiclass_noabn')
DATASET = os.environ.get('MEDCAP_DATASET', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'dataset'))
SPLITS_DIR = DATASET + '/splits_official'
TASKS = {
    'binary': ('binary', 'train_binary_official.csv', 'val_binary_official.csv', 'test_binary_official.csv', None),
    'multiclass': ('multiclass', 'Train_Categorical_official.csv', 'Val_Categorical_official.csv',
                   'Test_Categorical_official.csv', 'answers_dict_multiclass_official.json'),
    'multiclass_shared': ('multiclass_shared', 'Train_Shared_official.csv', 'Val_Shared_official.csv',
                          'Test_Shared_official.csv', 'answers_dict_multiclass_shared_official.json'),
    'multiclass_noabn': ('multiclass_noabn', 'Train_NoAbn_official.csv', 'Val_NoAbn_official.csv',
                         'Test_NoAbn_official.csv', 'answers_dict_multiclass_noabn_official.json'),
}
if TASK not in TASKS:
    raise SystemExit('MEDCAP_TASK must be one of {}'.format(', '.join(TASKS)))
_sub, _tr, _va, _te, _cls = TASKS[TASK]
_d = os.path.join(SPLITS_DIR, _sub)
IS_BINARY = TASK == 'binary'
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
_CAP_NAME = 'medgemma_captions_structured_combined_noplane.csv'
# the folder's own copy (data/, written by the V2 setup job), else the shared dataset folder
_CAP_DEFAULT = os.path.join(MODEL_DIR, 'data', _CAP_NAME)
if not os.path.isfile(_CAP_DEFAULT):
    _CAP_DEFAULT = os.path.join(DATASET, _CAP_NAME)
CAPTIONS_FILE = os.environ.get('MEDCAP_CAPTIONS', _CAP_DEFAULT)
DEFAULT_CAPTION = 'Medical image showing anatomical structures.'   # images without a caption

data_config = {
    'task': TASK,
    'train_metadata_path': os.path.join(_d, _tr),
    'val_metadata_path': os.path.join(_d, _va),
    'test_metadata_path': os.path.join(_d, _te),
    # binary: not used (yes / no); kept because utils.py reads the key
    'output_classes_file': os.path.join(_d, _cls) if _cls else DATASET + '/metadata/output_classes.json',
    'captions_file': CAPTIONS_FILE,
    'default_caption': DEFAULT_CAPTION,
    'image_dir': DATASET + '/Images',
    'metadata_separator': '|',
    'random_seed': 42,
    'rebuild_answers_dict': False,      # the class list is fixed by prepare_splits.py

    # text
    'bert_model': 'dmis-lab/biobert-base-cased-v1.2',
    'max_caption_length': 256,
    'max_question_length': 128,
    'max_text_length': 512,

    # kept for train.py (legacy single-split training, not used by run_medcapvqa.py)
    'captions_dir': 'generated_captions',
    'train_val_split_ratio': 0.9,
}

model_config = {
    'net_type': 'MedCaptionVQANet',
    'output_dir': './outputs',
    'is_binary': IS_BINARY,
    'n_classes': 1 if IS_BINARY else None,      # set from the class list in run_medcapvqa.py

    # optimisation (the MedCapVQA_V2 runner applies the same AdamW / learning rates / warm-up + cosine /
    # batch size 16 / loss to all models A-G; run_medcapvqa.py uses these values)
    'learning_rate': 5e-5,
    'bert_learning_rate': 2e-5,
    'batch_size': 16,
    'num_workers': 2,
    'weight_decay': 1e-4,
    'gradient_clip_value': 1.0,
    'scheduler_type': 'cosine_warmup',
    'warmup_steps': None,
    'warmup_ratio': 0.1,
    'cosine_restarts': False,
    'label_smoothing': 0.0 if IS_BINARY else 0.1,
    'use_focal_loss': False,
    'focal_loss_alpha': 1.0,
    'focal_loss_gamma': 2.0,

    # BEST CONFIGURATION: top 2 BioBERT layers fine-tuned for the whole run
    'bert_model': data_config['bert_model'],
    'text_input_size': 768,
    'freeze_bert': False,
    'bert_freeze_layers': 10,           # embeddings + layers 0-9 frozen -> layers 10, 11 trained
    'freeze_bert_epochs': None,         # never unfreeze the rest (train.py unfreezes at this epoch)

    # at most 10 epochs, early stopping after 3 without a better validation accuracy (as models A-F)
    'num_epochs': 10,
    'early_stopping_patience': 3,

    # reasoner architecture (unchanged)
    'caption_encoder_layers': 3,
    'caption_encoder_hidden': 512,
    'caption_encoder_heads': 8,
    'caption_encoder_dropout': 0.05,
    'question_encoder_layers': 2,
    'question_encoder_hidden': 512,
    'question_encoder_heads': 8,
    'question_encoder_dropout': 0.05,
    'fusion_hidden_size': 512,
    'fusion_heads': 8,
    'fusion_dropout': 0.05,
    'caption_pooling': 'attention',
    'question_pooling': 'attention',
    'classifier_hidden_sizes': [512, 256],
    'classifier_dropout': 0.1,
    'use_caption_attention': True,

    # bookkeeping
    'validation_frequency': 1,
    'save_best_model': True,
    'checkpoint_frequency': None,
    'log_clean_train_acc': False,
    'log_frequency': 100,
}
