#!/usr/bin/env python3
"""
MedCapVQA runner: training of Models A-G with the same training setup.

Models (letters as in the paper; folders in MEDCAPVQA_V2_ROOT, by default this repository)
  A  ModelA                      VGG-19 + FastText, BiLSTMs                         (AquaNet)
  B  ModelB                      VGG-19 + BioBERT, BiLSTMs                          (AquaNet-Bio)
  C  ModelC                      Med3D + BioBERT, BiLSTMs                           (AquaNet-MedRes)
  D  ModelD                      Med3D + BioBERT, cross-modal attention             (AquaNet-Att)
  E  ModelE                      ViT-B/16 (fine-tuned) + BioBERT, cross-attention   (AquaNet-ViT)
  F  ModelF_MedCapVQA/MedCapVQA  MedGemma captions (combined, no Plane field) + BioBERT reasoner
                                 (MedCapVQA)
  G  ModelG                      frozen Qwen2-VL-2B features + classifier           (frozen VLM)

Shared training setup (every model, every data configuration)
  optimiser   AdamW, weight decay 1e-4; learning rate 5e-5, and 2e-5 for the pretrained layers that
              are fine-tuned (E: the ViT; F: BioBERT's top 2 layers); linear warm-up over the first 10 %
              of the steps, then cosine decay to 1 % (one schedule over the epoch budget, stepped per
              batch); gradients clipped at norm 1.0; batch size 16
  loss        binary: binary cross-entropy; multiclass: cross-entropy with label smoothing 0.1
  epochs      30 (--max-epochs); the model is scored on the validation set after every epoch; with the
              default --patience 30 there is no early stopping; the weights of the epoch with the best
              validation accuracy are tested
  inputs      image (or its caption, F) and question only: no model receives the question type

Protocol
  1. The official VQA-Med 2019 train / validation / test files (prepare_splits.py, in
     <dataset>/splits_official/<configuration>/), with a side file of question types that is used
     only to score the test set per type.
  2. Data sizes 0.1, 0.2, ... 1.0; ten runs at every size. Each run of a size < 1.0 trains on a different
     random subset of the training images (all questions of a chosen image); the subset depends only on
     (run, size), so all models see the same subsets. At size 1.0 the runs differ in their seed.
  3. Test metrics: accuracy, precision, recall, F1 and ROC AUC (binary: positive class "yes", AUC of
     P(yes); multiclass: macro average over the classes present, weighted average also written, macro
     one-vs-rest AUC), for all questions and per question type (modality, plane, organ, abnormality,
     modality+plane+organ). Test scores are kept for ROC curves.

Reviewer analyses (Model F, MedCapVQA, only)
  --caption-variant  question_only | caption_only | shuffled_captions | random_captions
  --captions-file    another caption file (Image_ID, Caption; or Image_ID, Question, Caption)
  --test-perturb     re-score the trained weights on test captions with modality / plane / organ words
                     removed (caption_lexicon.py): <MODEL>/perturb/run_XX.csv
  --g-trainable-layers  number of fine-tuned BioBERT layers (default 2)

Outputs (under --out, default <V2 root>/results/<configuration>)
  <MODEL>/run_XX.csv                       one row per data size (RESULT_FIELDS), all questions
  <MODEL>/per_category/run_XX.csv          test metrics per question type
  <MODEL>/history/run_XX_size_YYY.csv      per-epoch train / validation loss and accuracy
  <MODEL>/predictions/run_XX_size_YYY.csv  test prediction per question
  <MODEL>/scores/run_XX_size_YYY.npz       test scores and question types (ROC curves)

Each model runs in its own process (the model folders share module names: config.py, model.py, ...).
"""
import argparse
import csv
import importlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and protocol constants (environment variables override the defaults)
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.environ.get('MEDCAP_DATASET', os.path.join(REPO_ROOT, 'dataset'))      # Images/, splits_official/
DEFAULT_ROOT = os.environ.get('MEDCAPVQA_V2_ROOT', REPO_ROOT)
MODELS = {      # paper letters (F = MedCapVQA, G = frozen VLM)
    'A': 'ModelA', 'B': 'ModelB', 'C': 'ModelC', 'D': 'ModelD', 'E': 'ModelE',
    'F': os.path.join('ModelF_MedCapVQA', 'MedCapVQA'), 'G': 'ModelG',
}
CAPTION_NAME = 'medgemma_captions_structured_combined_noplane.csv'
# precomputed features, shared by the models in the dataset folder ({task} = data configuration)
FEATURE_DIRS = {
    'vgg19': DATASET + '/features/all',                          # A, B: <Image_ID>.npz
    'med3d': DATASET + '/3DmedFeatures518',                      # C, D: <Image_ID>.npy.npz
    'vit_pixels': DATASET + '/MedViT_Image_Features',            # E: <Image_ID>.pt
    'text': DATASET + '/precomputedtext_{task}_official',        # B-E: <split>/<row>.npy
    'qwen2vl': DATASET + '/vlm_features_{task}_official',        # G
}
G_DEFAULT_TRAINABLE_LAYERS = 2
MODES = ('train', 'val', 'test')
DEFAULT_SIZES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
MAX_EPOCHS = 30            # as in the paper
PATIENCE = 30              # = MAX_EPOCHS: no early stopping; the best validation epoch is kept
# the shared training setup (all models)
SHARED = {
    'batch_size': 16,
    'learning_rate': 5e-5,
    'backbone_learning_rate': 2e-5,      # pretrained layers that are fine-tuned (E: ViT, F: BioBERT)
    'backbone_modules': ('vit_model', 'bert_model'),
    'weight_decay': 1e-4,
    'warmup_ratio': 0.1,
    'min_lr_factor': 0.01,
    'grad_clip': 1.0,
    'label_smoothing': 0.1,              # multiclass cross-entropy
}

TASKS = {
    'binary': {
        'splits_dir': os.environ.get('SPLITS_DIR_BIN', DATASET + '/splits_official/binary'),
        'files': {'train': 'train_binary_official.csv', 'val': 'val_binary_official.csv',
                  'test': 'test_binary_official.csv'},
        'binary': True,
    },
    # RadImageNet-VQA yes/no: the closed questions of 8,000 RadImageNet-VQA validation images, split by image
    # 80 / 10 / 10 into train / validation / test (radimagenet/prepare_radimagenet_eval.py). The tested
    # (best-validation) weights of every run are saved (save_best). Model F reads the RadImageNet alignment
    # captions (captions_file); Model G reads the images in image_dir.
    'radimagenet': {
        'splits_dir': os.environ.get('SPLITS_DIR_RAD', DATASET + '/splits_official/radimagenet'),
        'files': {'train': 'train_binary_radimagenet.csv', 'val': 'val_binary_radimagenet.csv',
                  'test': 'test_binary_radimagenet.csv'},
        'binary': True,
        'image_dir': os.environ.get('RADIMAGENET_IMAGE_DIR', DATASET + '/radimagenet_val8000/images'),
        'captions_file': os.environ.get('RADIMAGENET_G_CAPTIONS', DATASET + '/radimagenet_val8000/captions_for_G.csv'),
        'default_sizes': [1.0],
        'save_best': True,
    },
    # External yes/no test set: the closed questions of 500 further RadImageNet-VQA validation images (none of the
    # 8,000 above). Only used to TEST the saved VQA-Med binary models
    # (evaluate_saved.py); the train and val files are 16-row stubs the loaders need. Model F reads the
    # question-conditioned base-MedGemma captions of these questions; Model G reads the images in image_dir.
    'radext': {
        'splits_dir': os.environ.get('SPLITS_DIR_RADEXT', DATASET + '/splits_official/radext'),
        'files': {'train': 'train_binary_radext.csv', 'val': 'val_binary_radext.csv',
                  'test': 'test_binary_radext.csv'},
        'binary': True,
        'image_dir': os.environ.get('RADEXT_IMAGE_DIR', DATASET + '/radimagenet_ext500/images'),
        'captions_file': os.environ.get('RADEXT_G_CAPTIONS', DATASET + '/radimagenet_ext500/question_captions_base.csv'),
        'default_sizes': [1.0],
    },
    'multiclass': {
        'splits_dir': os.environ.get('SPLITS_DIR_MC', DATASET + '/splits_official/multiclass'),
        'files': {'train': 'Train_Categorical_official.csv', 'val': 'Val_Categorical_official.csv',
                  'test': 'Test_Categorical_official.csv'},
        'classes_file': 'answers_dict_multiclass_official.json',
    },
    # multiclass restricted to the answers that occur in train, validation AND test
    'multiclass_shared': {
        'splits_dir': os.environ.get('SPLITS_DIR_MS', DATASET + '/splits_official/multiclass_shared'),
        'files': {'train': 'Train_Shared_official.csv', 'val': 'Val_Shared_official.csv',
                  'test': 'Test_Shared_official.csv'},
        'classes_file': 'answers_dict_multiclass_shared_official.json',
    },
    # multiclass without the open abnormality questions (modality, plane, organ, yes/no abnormality)
    'multiclass_noabn': {
        'splits_dir': os.environ.get('SPLITS_DIR_NA', DATASET + '/splits_official/multiclass_noabn'),
        'files': {'train': 'Train_NoAbn_official.csv', 'val': 'Val_NoAbn_official.csv',
                  'test': 'Test_NoAbn_official.csv'},
        'classes_file': 'answers_dict_multiclass_noabn_official.json',
    },
}

RESULT_FIELDS = [
    'model', 'task', 'run', 'data_size', 'n_train_images', 'n_train', 'n_val', 'n_test',
    'best_epoch', 'epochs_trained', 'stopped_early',
    'train_acc_at_best', 'val_acc_at_best',
    'test_accuracy', 'test_precision', 'test_recall', 'test_f1',
    'test_precision_weighted', 'test_recall_weighted', 'test_f1_weighted',
    'test_auc', 'seconds',
]
CATEGORY_FIELDS = ['model', 'task', 'run', 'data_size', 'category', 'n_test',
                   'test_accuracy', 'test_precision', 'test_recall', 'test_f1',
                   'test_precision_weighted', 'test_recall_weighted', 'test_f1_weighted', 'test_auc']


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def is_binary(task):
    return bool(TASKS[task].get('binary', False))


def split_paths(task, splits_dir=None):
    t = TASKS[task]
    d = Path(splits_dir or t['splits_dir'])
    return {m: str(d / t['files'][m]) for m in MODES}


def types_path(split_csv):
    """Side file with the question type of every row of a prepared split file."""
    return os.path.splitext(split_csv)[0] + '_types.csv'


def load_pooled(paths):
    """Pooled table of the three prepared split files (train rows, then val, then test)."""
    parts = []
    for mode in MODES:
        df = pd.read_csv(paths[mode], sep='|', encoding='latin1', dtype=str, keep_default_na=False)
        types = types_path(paths[mode])
        if os.path.exists(types):
            t = pd.read_csv(types, dtype=str, keep_default_na=False)['Question_Type']
            if len(t) != len(df):
                raise RuntimeError('{} has {} rows, {} has {}'.format(types, len(t), paths[mode], len(df)))
            df['qtype'] = t.values
        else:
            df['qtype'] = ''
        df['source'] = mode
        df['source_idx'] = np.arange(len(df))
        parts.append(df)
    pooled = pd.concat(parts, ignore_index=True)
    pooled['pooled_row'] = np.arange(len(pooled))
    pooled['Image_ID'] = pooled['Image_ID'].astype(str).str.strip()
    pooled['answer_norm'] = pooled['Answer'].astype(str).str.strip()
    pooled.index = pooled['pooled_row'].values
    counts = {m: int((pooled['source'] == m).sum()) for m in MODES}
    return pooled, counts


def rows_of(pooled, mode):
    return pooled.loc[pooled['source'] == mode, 'pooled_row'].values


def subset_seed(run, size):
    """Seed for the training subset: same for every model, different per run and size."""
    return 10000 + 100 * run + int(round(size * 100))


def draw_subset(pooled, train_rows, size, run, sampling='image'):
    """Random training subset. sampling='image': a fraction of the training images with all
    their questions (questions about one image never split across subsets);
    'question': a fraction of the questions."""
    if size >= 1.0:
        return np.array(train_rows)
    rng = np.random.RandomState(subset_seed(run, size))
    tr = pooled.loc[train_rows]
    if sampling == 'question':
        k = max(1, int(round(size * len(train_rows))))
        return np.sort(rng.choice(train_rows, size=k, replace=False))
    images = np.array(sorted(tr['Image_ID'].unique()))
    k = max(1, int(round(size * len(images))))
    chosen = set(rng.choice(images, size=k, replace=False))
    return np.sort(tr.loc[tr['Image_ID'].isin(chosen), 'pooled_row'].values)


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def keep_last_guard(n_items, batch_size):
    """drop_last as in the original loaders, unless the subset is smaller than one batch."""
    return n_items > batch_size


def ensure_test_as_val(text_dir):
    """Most data generators only know 'train' and 'val'. The test set is loaded as 'val'
    with the test CSV, so its text features are reached through <text_dir>/test_as_val/val."""
    link_dir = os.path.join(text_dir, 'test_as_val')
    link = os.path.join(link_dir, 'val')
    os.makedirs(link_dir, exist_ok=True)
    if not os.path.exists(link):
        try:
            os.symlink(os.path.join('..', 'test'), link)
        except FileExistsError:
            pass
    return link_dir


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def label_to_answer_map(labels, golds):
    """Binary: the label value each model uses for 'yes' and 'no' (they differ between models)."""
    m = {}
    for l, g in zip(labels, golds):
        l = int(round(float(l)))
        if m.setdefault(l, g) != g:
            raise RuntimeError('label {} is used for both "{}" and "{}"'.format(l, m[l], g))
    if len(m) == 1:  # only one class present: the other label is the other answer
        (l, g), = m.items()
        m[1 - l] = 'no' if g == 'yes' else 'yes'
    return m


def compute_metrics(gold, pred, binary):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    out = {'accuracy': accuracy_score(gold, pred)}
    if binary:
        p, r, f, _ = precision_recall_fscore_support(gold, pred, pos_label='yes', average='binary',
                                                     zero_division=0)
        out.update(precision=p, recall=r, f1=f)
        out.update(precision_weighted=np.nan, recall_weighted=np.nan, f1_weighted=np.nan)
    else:
        labels = sorted(set(gold))   # answer classes present in the evaluated set
        p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=labels, average='macro',
                                                     zero_division=0)
        pw, rw, fw, _ = precision_recall_fscore_support(gold, pred, labels=labels, average='weighted',
                                                        zero_division=0)
        out.update(precision=p, recall=r, f1=f, precision_weighted=pw, recall_weighted=rw,
                   f1_weighted=fw)
    return out


def compute_auc(gold, scores, binary, classes):
    """Binary: ROC AUC of P(yes). Multiclass: macro one-vs-rest AUC over the classes that
    occur in the test set (a class needs positives and negatives to have an AUC)."""
    from sklearn.metrics import roc_auc_score
    gold = np.asarray(gold)
    if binary:
        y = (gold == 'yes').astype(int)
        return float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else float('nan')
    aucs = []
    for k, c in enumerate(classes):
        y = (gold == c).astype(int)
        if 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, scores[:, k]))
    return float(np.mean(aucs)) if aucs else float('nan')


def category_metrics(gold, pred, scores, qtypes, binary, classes):
    """Test metrics for each question type (same definitions as for all questions)."""
    out = []
    qtypes = np.asarray(qtypes)
    groups = [(c, np.where(qtypes == c)[0]) for c in sorted(set(qtypes) - {''})]
    # modality, plane and organ together (the closed attribute questions), when the task also has
    # other questions; otherwise this group would equal 'all'
    closed = np.where(np.isin(qtypes, ['modality', 'plane', 'organ']))[0]
    if len(closed) and len(closed) < len(qtypes) and len(set(qtypes[closed])) > 1:
        groups.append(('modality+plane+organ', closed))
    for c, idx in groups:
        g = [gold[i] for i in idx]
        p = [pred[i] for i in idx]
        m = compute_metrics(g, p, binary)
        m['auc'] = compute_auc(g, np.asarray(scores)[idx], binary, classes)
        m['category'], m['n'] = c, len(idx)
        out.append(m)
    return out


# ---------------------------------------------------------------------------
# Training loop shared by all models
# ---------------------------------------------------------------------------
class Trainer(object):
    """What the shared loop needs from a model adapter.

    model            torch module (state saved / restored for the best epoch)
    train_epoch()    -> (train_loss or None, train_acc)
    forward(batch)   -> (outputs, labels); binary outputs are probabilities unless
                        binary_logits is True; multiclass outputs are logits/scores
    eval_loader(rows)-> (loader, rows in loader order)
    after_epoch(train_loss)  scheduler step etc. (optional)
    loss_fn          when set, the validation loss is also recorded
    """
    binary_logits = False
    loss_fn = None

    def after_epoch(self, train_loss):
        pass


def predict(trainer, loader, binary):
    import torch
    model = trainer.model
    model.eval()
    outs, labels, losses = [], [], []
    with torch.no_grad():
        for batch in loader:
            out, lab = trainer.forward(batch)
            if trainer.loss_fn is not None:
                try:
                    losses.append(float(trainer.loss_fn(out, lab)))
                except Exception:
                    pass
            out = out.detach().float().cpu()
            lab = lab.detach().cpu()
            if binary:
                out = out.reshape(-1)
                if trainer.binary_logits:
                    out = torch.sigmoid(out)
                lab = lab.float().reshape(-1)
            else:
                out = out.reshape(len(out), -1)
                lab = lab.argmax(dim=1) if lab.ndim > 1 and lab.shape[-1] > 1 else lab.reshape(-1)
                lab = lab.long()
            outs.append(out)
            labels.append(lab)
    outs = torch.cat(outs).numpy() if outs else np.zeros((0,))
    labels = torch.cat(labels).numpy() if labels else np.zeros((0,))
    val_loss = float(np.mean(losses)) if losses else None
    return outs, labels, val_loss


def decode(outs, labels, rows, pooled, binary, classes):
    """Turn model outputs into answer strings (and scores for ROC curves)."""
    gold = pooled.loc[rows, 'answer_norm'].tolist()
    if len(gold) != len(outs):
        raise RuntimeError('{} outputs for {} questions'.format(len(outs), len(gold)))
    if binary:
        amap = label_to_answer_map(labels, gold)
        pred_label = (outs > 0.5).astype(int)
        pred = [amap[int(l)] for l in pred_label]
        p_yes = outs if amap[1] == 'yes' else 1.0 - outs
        return gold, pred, p_yes
    idx = outs.argmax(axis=1)
    pred = [classes[i] if i < len(classes) else '<none>' for i in idx]
    bad = sum(1 for l, g in zip(labels, gold) if int(l) >= len(classes) or classes[int(l)] != g)
    if bad:
        print('  WARNING: {} labels do not match the answer text (class file mismatch?)'.format(bad))
    z = outs - outs.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    return gold, pred, probs


def train_and_test(adapter, train_rows, val_rows, test_rows, max_epochs, patience, save_path=None):
    import torch
    binary = adapter.binary
    trainer = adapter.build(train_rows)
    val_loader, val_kept = adapter.cached_eval_loader(trainer, 'val', val_rows)

    history, best, best_state, wait = [], None, None, 0
    for epoch in range(max_epochs):
        t_loss, t_acc = trainer.train_epoch()
        outs, labels, v_loss = predict(trainer, val_loader, binary)
        gold, pred, _ = decode(outs, labels, val_kept, adapter.pooled, binary, adapter.classes)
        v_acc = float(np.mean([g == p for g, p in zip(gold, pred)])) if gold else 0.0
        trainer.after_epoch(t_loss)
        history.append({'epoch': epoch + 1, 'train_loss': t_loss, 'train_acc': t_acc,
                        'val_loss': v_loss, 'val_acc': v_acc})
        print('  epoch {:2d}: train acc {:.4f}  val acc {:.4f}{}'.format(
            epoch + 1, t_acc, v_acc, '' if v_loss is None else '  val loss {:.4f}'.format(v_loss)))
        if best is None or v_acc > best['val_acc']:
            best = history[-1]
            best_state = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print('  early stopping: no improvement for {} epochs'.format(patience))
                break

    trainer.model.load_state_dict(best_state)
    if save_path is not None:          # the tested weights (best validation epoch)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({'model': adapter.name, 'task': adapter.task, 'state_dict': best_state,
                    'best_epoch': best['epoch'], 'val_acc': best['val_acc'],
                    'model_config': {k: v for k, v in getattr(adapter, 'mc', {}).items()
                                     if isinstance(v, (int, float, str, bool, list, tuple, type(None)))},
                    'extra': adapter.checkpoint_extra()}, save_path)
        print('  saved best-validation weights ->', save_path)
    test_loader, test_kept = adapter.cached_eval_loader(trainer, 'test', test_rows)
    outs, labels, _ = predict(trainer, test_loader, binary)
    gold, pred, scores = decode(outs, labels, test_kept, adapter.pooled, binary, adapter.classes)
    metrics = compute_metrics(gold, pred, binary)
    metrics['auc'] = compute_auc(gold, scores, binary, adapter.classes)
    qtypes = adapter.pooled.loc[test_kept, 'qtype'].tolist()
    per_cat = category_metrics(gold, pred, scores, qtypes, binary, adapter.classes)
    extras = adapter.extra_tests(trainer, test_rows)
    n_train = trainer.n_train
    del trainer
    torch.cuda.empty_cache()
    return {'history': history, 'best': best, 'metrics': metrics, 'n_train': n_train,
            'n_val': len(val_kept), 'n_test': len(test_kept), 'stopped_early': len(history) < max_epochs,
            'test_rows': test_kept, 'gold': gold, 'pred': pred, 'scores': scores,
            'qtypes': qtypes, 'per_category': per_cat, 'extras': extras}



# ---------------------------------------------------------------------------
# Shared training setup
# ---------------------------------------------------------------------------
def shared_optimizer(model, n_steps):
    """AdamW: SHARED learning rate for all trainable parameters, the backbone rate for the pretrained
    modules that are fine-tuned; linear warm-up then cosine decay (MedCapVQA's create_optimizer_and_scheduler),
    stepped once per batch."""
    import torch
    from torch.optim.lr_scheduler import LambdaLR
    backbone, head = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone if any(m in name.split('.') for m in SHARED['backbone_modules']) else head).append(p)
    groups = [g for g in ({'params': backbone, 'lr': SHARED['backbone_learning_rate']},
                          {'params': head, 'lr': SHARED['learning_rate']}) if g['params']]
    opt = torch.optim.AdamW(groups, weight_decay=SHARED['weight_decay'])
    n_steps = max(1, int(n_steps))
    warm = max(1, min(int(SHARED['warmup_ratio'] * n_steps), n_steps // 2))

    def factor(step):
        if step < warm:
            return float(step) / float(warm)
        progress = float(step - warm) / float(max(1, n_steps - warm))
        return max(SHARED['min_lr_factor'], 0.5 * (1.0 + math.cos(math.pi * progress)))
    return opt, LambdaLR(opt, factor), {'backbone_params': sum(p.numel() for p in backbone),
                                        'other_params': sum(p.numel() for p in head)}


def shared_loss(binary, logits):
    """Binary: binary cross-entropy (on probabilities for models that end in a sigmoid, on logits for
    G); multiclass: cross-entropy with label smoothing 0.1."""
    import torch
    import torch.nn as nn

    class SharedLoss(nn.Module):
        def __init__(self):
            super().__init__()
            if binary:
                self.f = nn.BCEWithLogitsLoss() if logits else nn.BCELoss()
            else:
                self.f = nn.CrossEntropyLoss(label_smoothing=SHARED['label_smoothing'])

        def forward(self, out, lab):
            lab = lab.to(out.device)
            if binary:
                out = out.reshape(-1).float()
                if not logits:
                    out = out.clamp(1e-7, 1 - 1e-7)
                return self.f(out, lab.reshape(-1).float())
            if lab.ndim > 1 and lab.shape[-1] > 1:
                lab = lab.argmax(dim=1)
            return self.f(out.float(), lab.reshape(-1).long())
    return SharedLoss()


class SharedTrainer(Trainer):
    """The same training epoch for every model: forward, shared loss, backward, clip, AdamW step,
    scheduler step (per batch)."""

    def __init__(self, model, loader, forward, binary, binary_logits, max_epochs, n_train, eval_loader,
                 label=''):
        import torch
        self.model = model
        self.loader = loader
        self._forward = forward
        self._eval_loader = eval_loader
        self.binary = binary
        self.binary_logits = binary_logits
        self.n_train = n_train
        self.loss_fn = shared_loss(binary, binary_logits)
        self.opt, self.scheduler, info = shared_optimizer(model, len(loader) * max_epochs)
        print('  {}: AdamW lr {} ({:,} parameters){}, batch {}, {} steps per epoch'.format(
            label, SHARED['learning_rate'], info['other_params'],
            '' if not info['backbone_params'] else ' and {} (fine-tuned pretrained layers, {:,} parameters)'.format(
                SHARED['backbone_learning_rate'], info['backbone_params']),
            SHARED['batch_size'], len(loader)))
        self._torch = torch

    def forward(self, batch):
        return self._forward(batch)

    def eval_loader(self, rows):
        return self._eval_loader(rows)

    def train_epoch(self):
        torch = self._torch
        self.model.train()
        tot_loss, correct, total, nb = 0.0, 0, 0, 0
        for batch in self.loader:
            out, lab = self._forward(batch)
            loss = self.loss_fn(out, lab)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],
                                           SHARED['grad_clip'])
            self.opt.step()
            self.scheduler.step()
            with torch.no_grad():
                lab = lab.to(out.device)
                if self.binary:
                    p = out.detach().reshape(-1).float()
                    p = torch.sigmoid(p) if self.binary_logits else p
                    correct += int(((p > 0.5).long() == lab.reshape(-1).round().long()).sum())
                else:
                    l = lab.argmax(dim=1) if lab.ndim > 1 and lab.shape[-1] > 1 else lab.reshape(-1)
                    correct += int((out.detach().argmax(dim=1) == l.long()).sum())
                total += int(lab.shape[0])
            tot_loss += float(loss)
            nb += 1
        return tot_loss / max(nb, 1), correct / max(total, 1)


# ---------------------------------------------------------------------------
# Model adapters
#
# Each adapter imports its model folder's config, data generator and model, points the config at
# the split files of the data configuration and builds the model; training is SharedTrainer.
# ---------------------------------------------------------------------------
class Adapter(object):
    name = '?'

    def __init__(self, args, pooled):
        import torch
        self.args = args
        self.task = args.task
        self.binary = is_binary(args.task)
        self.pooled = pooled
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.row_to_item = {}
        self.classes = args.classes          # multiclass: index -> answer
        self._eval_cache = {}

    def items(self, rows):
        kept = [int(r) for r in rows if int(r) in self.row_to_item]
        return [self.row_to_item[r] for r in kept], kept

    def point_config(self, dc):
        dc['train_metadata_path'] = self.args.paths['train']
        dc['val_metadata_path'] = self.args.paths['val']
        dc['test_metadata_path'] = self.args.paths['test']
        if dc.get('text_features_pattern'):         # shared BioBERT features of this data configuration
            dc['text_features_dir'] = dc['text_features_pattern'].format(task=self.task)
        if not self.binary:
            dc['output_classes_file'] = self.args.classes_file
        if TASKS[self.task].get('image_dir') and 'image_dir' in dc:   # models that read the images (G)
            dc['image_dir'] = TASKS[self.task]['image_dir']

    def config_for(self, mode):
        """(data_config, mode argument) that makes a 'train'/'val'-only generator load `mode`."""
        if mode in ('train', 'val'):
            return self.dc, mode
        dc = dict(self.dc)
        dc['val_metadata_path'] = self.args.paths['test']
        if dc.get('text_features_dir'):
            dc['text_features_dir'] = ensure_test_as_val(dc['text_features_dir'])
        return dc, 'val'

    def cached_eval_loader(self, trainer, mode, rows):
        key = (mode, len(rows))
        if key not in self._eval_cache:
            self._eval_cache[key] = trainer.eval_loader(rows)
        return self._eval_cache[key]

    def classifier_units(self, binary_units, multi_units):
        n = 1 if self.binary else self.args.n_classes
        self.mc['n_classes'] = n
        self.mc['n_dense1_units'], self.mc['n_dense2_units'] = binary_units if self.binary else multi_units

    def extra_tests(self, trainer, test_rows):
        """Additional test-time evaluations (Model F: caption perturbation)."""
        return []

    def checkpoint_extra(self):
        """What a saved model needs besides its weights (G: the feature standardisation)."""
        return {}


# ----------------------------- Models A-E ----------------------------------
class AdapterFeatures(Adapter):
    """A-E: (image input, question input, label) from the folder's DataGenerator, which reads the
    precomputed features in the dataset folder (see FEATURE_DIRS; generate_features.py)."""
    NET = {'A': 'AquaNet', 'B': 'MedVQANet', 'C': 'MedVQANet', 'D': 'MedVQANet', 'E': 'MedVQANet'}
    # classifier sizes as in the original configs (binary, multiclass); E keeps 512 / 256 for both
    UNITS = {'E': ((512, 256), (512, 256))}

    def __init__(self, name, *a):
        Adapter.__init__(self, *a)
        self.name = name

    def setup(self):
        cfg = importlib.import_module('config')
        self.dc, self.mc = cfg.data_config, cfg.model_config
        self.point_config(self.dc)
        self.classifier_units(*self.UNITS.get(self.name, ((256, 128), (1024, 1024))))
        self.dg = importlib.import_module('data_generator')
        self.Net = getattr(importlib.import_module('model'), self.NET[self.name])

    def prepare(self):
        from torch.utils.data import ConcatDataset
        self.setup()
        missing = [p for p in (self.dc.get('feat_dir'), self.dc.get('text_features_dir')) if p and not os.path.isdir(p)]
        if missing:
            sys.exit('{}: feature folder(s) missing: {} - run generate_features.py --model {} --task {}'.format(
                self.name, ', '.join(missing), self.name, self.task))
        parts, offset = [], 0
        for mode in MODES:
            dc, gmode = self.config_for(mode)
            ds = self.dg.DataGenerator(dc, mode=gmode)
            rows = rows_of(self.pooled, mode)
            for i, src in enumerate(ds.kept_idx):
                self.row_to_item[int(rows[src])] = offset + i
            offset += len(ds)
            parts.append(ds)
        self.ds = ConcatDataset(parts)

    def _loader(self, items, train):
        import torch
        from torch.utils.data import DataLoader, Subset
        bs = SHARED['batch_size']
        return DataLoader(Subset(self.ds, items), batch_size=bs, shuffle=train,
                          drop_last=train and keep_last_guard(len(items), bs),
                          num_workers=self.mc.get('num_workers', 0), pin_memory=torch.cuda.is_available(),
                          collate_fn=self.dg.collate_fn)

    def build(self, train_rows):
        import torch
        dev = self.device
        items, _ = self.items(train_rows)
        model = self.Net(self.mc).to(dev)

        def forward(b):
            return model(b[0].to(dev, dtype=torch.float), b[1].to(dev, dtype=torch.float)), b[2]

        def eval_loader(rows):
            it, kept = self.items(rows)
            return self._loader(it, False), kept
        return SharedTrainer(model, self._loader(items, True), forward, self.binary, False,
                             self.args.max_epochs, len(items), eval_loader, label=self.name)


# ----------------------------- Model G (frozen Qwen2-VL) -------------------
class AdapterVLM(Adapter):
    """Frozen Qwen2-VL-2B: pooled last-layer features cached once per data configuration in
    <dataset>/vlm_features_<configuration>_official/, then FastClassifier on the (standardised) vectors."""
    name = 'G'

    def setup(self):
        cfg = importlib.import_module('config')
        self.dc, self.mc = cfg.data_config, cfg.model_config
        self.point_config(self.dc)
        self.classifier_units((512, 256), (1024, 1024))
        self.cache = self.mc['feature_cache_pattern'].format(task=self.task)
        self.dg = importlib.import_module('data_generator')
        self.m = importlib.import_module('model')

    def checkpoint_extra(self):
        return {'feature_standardisation': getattr(self, 'feature_stats', None),
                'feature_cache': self.cache}

    def _cache_ok(self):
        return all(os.path.exists(os.path.join(self.cache, mode, 'features.pt')) for mode in MODES) and \
            os.path.exists(os.path.join(self.cache, 'valid_indices.json'))

    def prepare(self):
        import torch
        from torch.utils.data import TensorDataset
        self.setup()
        if not self._cache_ok():
            print('G: extracting Qwen2-VL features into', self.cache)
            self._extract_features()
        with open(os.path.join(self.cache, 'valid_indices.json')) as f:
            valid = json.load(f)
        feats, labels, offset = [], [], 0
        for mode in MODES:
            x = torch.load(os.path.join(self.cache, mode, 'features.pt'), map_location='cpu').float()
            y = torch.load(os.path.join(self.cache, mode, 'labels.pt'), map_location='cpu')
            assert len(x) == len(valid[mode]), 'G: cached features do not match valid rows ({})'.format(mode)
            rows = rows_of(self.pooled, mode)
            for i, src in enumerate(valid[mode]):
                self.row_to_item[int(rows[src])] = offset + i
            offset += len(x)
            feats.append(x)
            labels.append(y.float() if self.binary else y.long())
        if self.mc.get('standardize_features', False):
            mu, sd = feats[0].mean(0, keepdim=True), feats[0].std(0, keepdim=True).clamp(min=1e-6)
            feats = [(x - mu) / sd for x in feats]            # statistics of the training split only
            self.feature_stats = {'mean': mu.squeeze(0), 'std': sd.squeeze(0)}
            print('G: features standardised with the training-split mean / SD')
        self.ds = TensorDataset(torch.cat(feats), torch.cat(labels))

    def _extract_features(self):
        """Pooled last hidden state of the frozen VLM (masked mean over the tokens), per split."""
        import torch
        from torch.utils.data import DataLoader
        dg, mc = self.dg, self.mc
        base_collate = dg.collate_fn

        def collate(batch):
            mm = [item.pop('mm_token_type_ids') for item in batch if 'mm_token_type_ids' in item]
            out = base_collate(batch)
            if mm:
                padded = torch.zeros(len(mm), max(t.shape[0] for t in mm), dtype=torch.long)
                for j, t in enumerate(mm):
                    padded[j, :t.shape[0]] = t
                out['mm_token_type_ids'] = padded
            return out

        model = self.m.MedVQAVLM(mc)
        dev = model.vlm_device
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        valid = {}
        for mode in MODES:
            dc, gmode = self.config_for(mode)
            ds = dg.MedVQADataset(dc, mc, mode=gmode)
            valid[mode] = [int(i) for i in ds.valid_indices]
            loader = DataLoader(ds, batch_size=mc['feature_batch_size'], shuffle=False, pin_memory=True,
                                num_workers=mc['num_workers'], collate_fn=collate, drop_last=False)
            feats, labels = [], []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                for i, batch in enumerate(loader):
                    mask = batch['attention_mask'].to(dev)
                    kw = {'input_ids': batch['input_ids'].to(dev), 'attention_mask': mask,
                          'pixel_values': batch['pixel_values'].to(dev, dtype=torch.float16),
                          'output_hidden_states': True, 'return_dict': True, 'use_cache': False}
                    if 'image_grid_thw' in batch:
                        kw['image_grid_thw'] = batch['image_grid_thw'].to(dev)
                    if 'mm_token_type_ids' in batch:
                        kw['mm_token_type_ids'] = batch['mm_token_type_ids'].to(dev)
                    hidden = model.vlm(**kw).hidden_states[-1]
                    m = mask.unsqueeze(-1).to(hidden.dtype)
                    feats.append(((hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)).float().cpu())
                    labels.append(batch['labels'])
                    if (i + 1) % 25 == 0:
                        print('  G {}: {} / {} batches'.format(mode, i + 1, len(loader)))
            out_dir = os.path.join(self.cache, mode)
            os.makedirs(out_dir, exist_ok=True)
            torch.save(torch.cat(feats), os.path.join(out_dir, 'features.pt'))
            torch.save(torch.cat(labels), os.path.join(out_dir, 'labels.pt'))
            print('  G {}: saved {} feature vectors'.format(mode, sum(len(f) for f in feats)))
        with open(os.path.join(self.cache, 'valid_indices.json'), 'w') as f:
            json.dump(valid, f)
        del model
        torch.cuda.empty_cache()

    def build(self, train_rows):
        import torch
        from torch.utils.data import DataLoader, Subset
        dev, bs = self.device, SHARED['batch_size']
        items, _ = self.items(train_rows)
        model = self.m.FastClassifier(self.mc).to(dev)
        loader = DataLoader(Subset(self.ds, items), batch_size=bs, shuffle=True,
                            drop_last=keep_last_guard(len(items), bs))

        def forward(b):
            return model(b[0].to(dev)), b[1]

        def eval_loader(rows):
            it, kept = self.items(rows)
            return DataLoader(Subset(self.ds, it), batch_size=bs, shuffle=False), kept
        return SharedTrainer(model, loader, forward, self.binary, False, self.args.max_epochs,
                             len(items), eval_loader, label='G')


# ----------------------------- Model F (MedCapVQA) -------------------------
class AdapterCaption(Adapter):
    """MedCapVQA reasoner: caption + question -> BioBERT encoders -> cross-attention -> classifier.
    The top --g-trainable-layers (default 2) BioBERT layers are fine-tuned for every epoch; the
    embeddings and the lower layers stay frozen."""
    name = 'F'
    DEFAULT_CAPTION = 'Medical image showing anatomical structures.'  # same fill as train.py

    def setup(self):
        os.environ['MEDCAP_TASK'] = 'binary' if self.binary else self.task   # F's config knows the VQA-Med tasks
        cfg = importlib.import_module('config')
        self.dc, self.mc = cfg.data_config, cfg.model_config
        self.point_config(self.dc)
        self.dc['captions_file'] = self.args.captions_file
        self.mc['is_binary'] = self.binary
        self.mc['n_classes'] = 1 if self.binary else self.args.n_classes
        k = getattr(self.args, 'g_trainable_layers', None)
        k = G_DEFAULT_TRAINABLE_LAYERS if k is None else k
        self.mc['freeze_bert'] = (k == 0)
        self.mc['bert_freeze_layers'] = 12 - k
        self.mc['batch_size'] = SHARED['batch_size']
        print('F: BioBERT top {} of 12 layers fine-tuned'.format(k))
        self.ft = importlib.import_module('train')
        self.DataGenerator = importlib.import_module('data_generator').CaptionVQADataGenerator
        self.answers_dict = {} if self.binary else {c: i for i, c in enumerate(self.classes) if c is not None}

    def prepare(self):
        self.setup()
        caps = pd.read_csv(self.dc['captions_file'], encoding='utf-8', dtype=str, keep_default_na=False)
        caps['Image_ID'] = caps['Image_ID'].astype(str).str.strip()
        df = self.pooled[['pooled_row', 'Image_ID', 'Question', 'answer_norm', 'qtype']].rename(
            columns={'answer_norm': 'Answer'})
        if 'Question' in caps.columns:       # one caption per question (question-conditioned)
            caps['Question'] = caps['Question'].str.strip()
            caps = caps.drop_duplicates(['Image_ID', 'Question'])
            df = df.merge(caps[['Image_ID', 'Question', 'Caption']], on=['Image_ID', 'Question'], how='left')
            print('F: per-question captions from', os.path.basename(self.dc['captions_file']))
        else:
            caps = caps.drop_duplicates('Image_ID')
            df = df.merge(caps[['Image_ID', 'Caption']], on='Image_ID', how='left')
            print('F: captions from', self.dc['captions_file'])
        missing = int(df['Caption'].isna().sum() + (df['Caption'].fillna('').str.strip() == '').sum())
        if missing:
            print('F: {} questions have no caption -> default caption'.format(missing))
        df['Caption'] = df['Caption'].fillna('').replace('', self.DEFAULT_CAPTION)
        assert len(df) == len(self.pooled)
        df = self.apply_variant(df, getattr(self.args, 'caption_variant', 'normal'))
        self.df = df.set_index('pooled_row', drop=False)
        self.row_to_item = {int(r): int(r) for r in self.df.index}

    def apply_variant(self, df, variant):
        """Shortcut baselines (applied to every split, so the reasoner is retrained on them)."""
        if variant in (None, '', 'normal'):
            return df
        rng = np.random.RandomState(getattr(self.args, 'variant_seed', 1234))
        df = df.copy()
        if variant == 'question_only':
            df['Caption'] = 'no caption available'
        elif variant == 'caption_only':
            df['Question'] = 'question'
        elif variant in ('shuffled_captions', 'random_captions'):
            per_image = df.drop_duplicates('Image_ID').set_index('Image_ID')['Caption']
            ids = per_image.index.to_numpy()
            if variant == 'shuffled_captions':
                perm = rng.permutation(len(ids))
                while len(ids) > 1 and (perm == np.arange(len(ids))).any():   # no image keeps its own caption
                    fixed = np.where(perm == np.arange(len(ids)))[0]
                    swap = rng.randint(0, len(ids), size=len(fixed))
                    perm[fixed], perm[swap] = perm[swap], perm[fixed]
                new = dict(zip(ids, per_image.to_numpy()[perm]))
            else:
                vocab = np.array(' '.join(per_image.tolist()).split())
                new = {i: ' '.join(rng.choice(vocab, size=max(1, len(c.split())))) for i, c in per_image.items()}
            if 'Question' in df and df.duplicated(['Image_ID']).any() and not df.groupby('Image_ID')['Caption'].nunique().eq(1).all():
                print('F: note - per-question captions are replaced by one caption per image for', variant)
            df['Caption'] = df['Image_ID'].map(new)
        else:
            raise SystemExit('unknown --caption-variant {}'.format(variant))
        print('F: caption variant {} (e.g. {!r} | {!r})'.format(variant, df['Question'].iloc[0][:60],
                                                                df['Caption'].iloc[0][:80]))
        return df

    def extra_tests(self, trainer, test_rows):
        """Re-score the trained weights on test captions with attribute words removed."""
        perturb = [p for p in (getattr(self.args, 'test_perturb', '') or '').split(',') if p]
        if not perturb:
            return []
        import caption_lexicon as lex
        out, original = [], self.df['Caption'].copy()
        for p in perturb:
            types = list(lex.TYPES) if p == 'all' else [p]
            if any(t not in lex.TYPES for t in types):
                raise SystemExit('unknown --test-perturb {} (use modality, plane, organ, all)'.format(p))
            self.df['Caption'] = original
            test_idx = [int(r) for r in test_rows]
            self.df.loc[test_idx, 'Caption'] = [lex.remove_type_words(c, types) or self.DEFAULT_CAPTION
                                                for c in original.loc[test_idx]]
            loader, kept = trainer.eval_loader(test_rows)
            outs, labels, _ = predict(trainer, loader, self.binary)
            gold, pred, scores = decode(outs, labels, kept, self.pooled, self.binary, self.classes)
            m = compute_metrics(gold, pred, self.binary)
            m['auc'] = compute_auc(gold, scores, self.binary, self.classes)
            qtypes = self.pooled.loc[kept, 'qtype'].tolist()
            out.append({'perturbation': p, 'metrics': m, 'n': len(gold),
                        'per_category': category_metrics(gold, pred, scores, qtypes, self.binary, self.classes)})
            print('  test with {} words removed: accuracy {:.4f}'.format(p, m['accuracy']))
        self.df['Caption'] = original
        return out

    def checkpoint_extra(self):
        return {'captions_file': self.dc['captions_file'],
                'bert_freeze_layers': self.mc['bert_freeze_layers']}

    def _dataset(self, rows, mode):
        sub = self.df.loc[[int(r) for r in rows]].reset_index(drop=True)
        return self.DataGenerator(self.dc, mode=mode, dataframe=sub, answers_dict=self.answers_dict,
                                  n_classes=self.mc['n_classes'])


    def build(self, train_rows):
        import torch
        from torch.utils.data import DataLoader
        dev, mc, ft, bs = self.device, self.mc, self.ft, SHARED['batch_size']
        train_ds = self._dataset(train_rows, 'train')
        loader = DataLoader(train_ds, batch_size=bs, num_workers=mc['num_workers'],
                            pin_memory=torch.cuda.is_available(), shuffle=True,
                            drop_last=keep_last_guard(len(train_ds), bs))
        model, _ = ft.create_model_and_loss(mc, dev)      # the shared loss replaces the folder's loss
        n_classes = mc['n_classes']

        def forward(b):
            cap, que, lab = ft.move_batch_to_device(b, dev, n_classes)
            return model(cap, que), lab

        def eval_loader(rows):
            ds = self._dataset(rows, 'val')
            kept = ds.caption_data['pooled_row'].astype(int).tolist()
            return DataLoader(ds, batch_size=bs, num_workers=mc['num_workers'],
                              pin_memory=torch.cuda.is_available(), shuffle=False, drop_last=False), kept
        return SharedTrainer(model, loader, forward, self.binary, True, self.args.max_epochs,
                             len(train_ds), eval_loader, label='F')


def make_adapter(name, args, pooled):
    if name in ('A', 'B', 'C', 'D', 'E'):
        return AdapterFeatures(name, args, pooled)
    return {'F': AdapterCaption, 'G': AdapterVLM}[name](args, pooled)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def parse_runs(text):
    out = []
    for part in text.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def done_keys(path):
    if not path.exists():
        return set()
    with path.open() as f:
        return {(int(r['run']), round(float(r['data_size']), 2)) for r in csv.DictReader(f)}


def tag(run, size):
    return 'run_{:02d}_size_{:03d}'.format(run, int(round(size * 100)))


def write_outputs(out_dir, model, run, size, res, classes, binary):
    d = out_dir / model
    for sub in ('history', 'predictions', 'scores'):
        (d / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res['history']).to_csv(d / 'history' / (tag(run, size) + '.csv'), index=False)
    pd.DataFrame({'pooled_row': res['test_rows'], 'question_type': res['qtypes'], 'gold': res['gold'],
                  'pred': res['pred']}).to_csv(d / 'predictions' / (tag(run, size) + '.csv'), index=False)
    np.savez_compressed(d / 'scores' / (tag(run, size) + '.npz'),
                        rows=np.asarray(res['test_rows']), gold=np.asarray(res['gold']),
                        qtypes=np.asarray(res['qtypes']),
                        scores=np.asarray(res['scores'], dtype=np.float32),
                        classes=np.asarray(['no', 'yes'] if binary else classes))


def write_perturb_rows(out_dir, model, task, run, size, res):
    if not res.get('extras'):
        return
    path = out_dir / model / 'perturb' / 'run_{:02d}.csv'.format(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['model', 'task', 'run', 'data_size', 'perturbation', 'category', 'n_test'] + \
        ['test_' + k for k in ('accuracy', 'precision', 'recall', 'f1', 'f1_weighted', 'auc')]
    new = not path.exists()
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for e in res['extras']:
            for cat, m, n in [('all', e['metrics'], e['n'])] + [(c['category'], c, c['n']) for c in e['per_category']]:
                row = {'model': model, 'task': task, 'run': run, 'data_size': size, 'perturbation': e['perturbation'],
                       'category': cat, 'n_test': n}
                for k in ('accuracy', 'precision', 'recall', 'f1', 'f1_weighted', 'auc'):
                    v = m.get(k)
                    row['test_' + k] = '' if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 6)
                w.writerow(row)


def write_category_rows(out_dir, model, task, run, size, res):
    path = out_dir / model / 'per_category' / 'run_{:02d}.csv'.format(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CATEGORY_FIELDS)
        if new:
            w.writeheader()
        for m in res['per_category']:
            row = {'model': model, 'task': task, 'run': run, 'data_size': size, 'category': m['category'],
                   'n_test': m['n']}
            for k in ('accuracy', 'precision', 'recall', 'f1', 'precision_weighted', 'recall_weighted',
                      'f1_weighted', 'auc'):
                v = m.get(k)
                row['test_' + k] = '' if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 6)
            w.writerow(row)


def main(task, description=__doc__):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=sorted(MODELS))
    p.add_argument('--root', default=DEFAULT_ROOT, help='folder holding the model folders (default: this repository)')
    p.add_argument('--splits-dir', default=None, help='prepared split files (prepare_splits.py)')
    p.add_argument('--captions-file', default=None,
                   help='Model F captions (default: ModelF_MedCapVQA/MedCapVQA/data/{})'.format(CAPTION_NAME))
    p.add_argument('--runs', default='1-10', help='e.g. 1-10, 3 or 1,4,7')
    p.add_argument('--sizes', default=','.join(str(s) for s in TASKS[task].get('default_sizes', DEFAULT_SIZES)))
    p.add_argument('--save-best-sizes', default='',
                   help='with --save-best: save checkpoints only at these sizes (e.g. 1.0); default every size')
    p.add_argument('--full-size-runs', type=int, default=10,
                   help='how many runs train on the whole training set (size 1.0); default 10 (every run)')
    p.add_argument('--sampling', choices=['image', 'question'], default='image')
    p.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    p.add_argument('--patience', type=int, default=PATIENCE)
    p.add_argument('--batch-size', type=int, default=None,
                   help='batch size for this run (default: the shared setup, {})'.format(SHARED['batch_size']))
    p.add_argument('--out', default=None, help='results folder (default: <root>/results/{})'.format(task))
    p.add_argument('--prepare-only', action='store_true', help='load data / build caches, then exit')
    p.add_argument('--save-best', action='store_true', default=TASKS[task].get('save_best', False),
                   help='save the tested (best-validation) weights to <out>/<MODEL>/checkpoints/ '
                        '(default for this configuration: {})'.format(TASKS[task].get('save_best', False)))
    p.add_argument('--caption-variant', default='normal',
                   choices=['normal', 'question_only', 'caption_only', 'shuffled_captions', 'random_captions'],
                   help='Model F shortcut baselines (see the module description)')
    p.add_argument('--variant-seed', type=int, default=1234, help='seed of the shuffled / random captions')
    p.add_argument('--test-perturb', default='', help='Model F: e.g. modality,plane,organ,all')
    p.add_argument('--bert-trainable-layers', '--g-trainable-layers', dest='g_trainable_layers', type=int,
                   default=None, choices=range(0, 13), metavar='0-12',
                   help='Model F: fine-tune the top K of the 12 BioBERT layers (0 = frozen); default 2 '
                        '(the paper uses 0 for binary questions)')
    args = p.parse_args()
    args.task = task
    if args.batch_size:
        SHARED['batch_size'] = args.batch_size
    if (args.caption_variant != 'normal' or args.test_perturb or args.g_trainable_layers is not None) \
            and args.model != 'F':
        sys.exit('--caption-variant / --test-perturb / --bert-trainable-layers apply to Model F (MedCapVQA) only')

    out_dir = Path(args.out).resolve() if args.out else Path(args.root) / 'results' / task
    model_dir = Path(args.root) / MODELS[args.model]
    if not model_dir.is_dir():
        sys.exit('Model folder not found: {}'.format(model_dir))
    args.paths = split_paths(task, args.splits_dir)
    for m, pth in args.paths.items():
        if not os.path.exists(pth):
            sys.exit('{} split not found: {} (the official splits in <dataset>/splits_official)'.format(m, pth))
    if args.model == 'F':
        if args.captions_file is None:
            args.captions_file = TASKS[task].get('captions_file') or \
                str(Path(args.root) / MODELS['F'] / 'data' / CAPTION_NAME)
        args.captions_file = os.path.abspath(args.captions_file)
        if not os.path.isfile(args.captions_file):
            p.error('caption file {} not found (see README: Captions)'.format(args.captions_file))
        print('F: captions from', args.captions_file)

    pooled, counts = load_pooled(args.paths)
    if is_binary(task):
        bad = set(pooled['answer_norm']) - {'yes', 'no'}
        if bad:
            sys.exit('binary split has answers other than yes/no: {}'.format(sorted(bad)[:5]))
        args.classes, args.n_classes, args.answers_dict, args.classes_file = ['no', 'yes'], 1, {}, None
    else:
        args.classes_file = str(Path(args.paths['train']).parent / TASKS[task]['classes_file'])
        with open(args.classes_file) as f:
            args.answers_dict = json.load(f)
        n = max(args.answers_dict.values()) + 1
        args.classes = [None] * n
        for a, i in args.answers_dict.items():
            if args.classes[i] is None or a == a.strip():
                args.classes[i] = a.strip()
        args.n_classes = n
        missing = set(pooled['answer_norm']) - set(args.classes)
        if missing:
            sys.exit('answers missing from {}: {}'.format(args.classes_file, sorted(missing)[:5]))
    print('{} task: {} train / {} val / {} test questions{}'.format(
        task, counts['train'], counts['val'], counts['test'],
        '' if is_binary(task) else ', {} classes'.format(args.n_classes)))

    import torch
    if torch.cuda.is_available():         # RTX PRO 6000 (Blackwell): TF32 tensor cores for float32 matmuls
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    sys.path.insert(0, str(model_dir))
    os.chdir(str(model_dir))
    adapter = make_adapter(args.model, args, pooled)
    adapter.prepare()
    if os.environ.get('MEDCAP_NUM_WORKERS') and hasattr(adapter, 'mc'):     # data-loader workers override
        adapter.mc['num_workers'] = int(os.environ['MEDCAP_NUM_WORKERS'])
    usable = {m: sum(1 for r in rows_of(pooled, m) if int(r) in adapter.row_to_item) for m in MODES}
    print('{}: usable questions {}'.format(args.model, usable))
    if not all(usable.values()):
        sys.exit('{}: a split has no usable questions - run generate_features.py first'.format(args.model))
    print('shared setup: ' + ', '.join('{} {}'.format(k, v) for k, v in SHARED.items()) +
          ', max {} epochs, patience {}'.format(args.max_epochs, args.patience))
    if args.prepare_only:
        return

    (out_dir / args.model).mkdir(parents=True, exist_ok=True)
    split_file = out_dir / 'split_{}.csv'.format(task)
    if not split_file.exists():
        pooled[['pooled_row', 'source', 'source_idx', 'Image_ID', 'Question', 'Answer']].to_csv(
            split_file, index=False)

    train_rows, val_rows, test_rows = (rows_of(pooled, m) for m in MODES)
    sizes = [round(float(s), 2) for s in args.sizes.split(',')]
    for run in parse_runs(args.runs):
        out_file = out_dir / args.model / 'run_{:02d}.csv'.format(run)
        finished = done_keys(out_file)
        for size in sizes:
            if size >= 1.0 and run > args.full_size_runs:
                continue
            if (run, size) in finished:
                print('skip run {} size {} (already in {})'.format(run, size, out_file.name))
                continue
            print('=== Model {} {} run {} size {} ==='.format(args.model, task, run, size))
            subset = draw_subset(pooled, train_rows, size, run, args.sampling)
            set_seed(subset_seed(run, size))
            t0 = time.time()
            keep = not args.save_best_sizes or size in {round(float(x), 2) for x in args.save_best_sizes.split(',')}
            ckpt = str(out_dir / args.model / 'checkpoints' / (tag(run, size) + '.pt')) if args.save_best and keep else None
            res = train_and_test(adapter, subset, val_rows, test_rows, args.max_epochs, args.patience, ckpt)
            m, b = res['metrics'], res['best']
            row = {
                'model': args.model, 'task': task, 'run': run, 'data_size': size,
                'n_train_images': int(pooled.loc[subset, 'Image_ID'].nunique()),
                'n_train': res['n_train'], 'n_val': res['n_val'], 'n_test': res['n_test'],
                'best_epoch': b['epoch'], 'epochs_trained': len(res['history']),
                'stopped_early': int(res['stopped_early']),
                'train_acc_at_best': round(float(b['train_acc']), 6),
                'val_acc_at_best': round(float(b['val_acc']), 6),
                'test_accuracy': m['accuracy'], 'test_precision': m['precision'],
                'test_recall': m['recall'], 'test_f1': m['f1'],
                'test_precision_weighted': m['precision_weighted'],
                'test_recall_weighted': m['recall_weighted'], 'test_f1_weighted': m['f1_weighted'],
                'test_auc': m['auc'], 'seconds': round(time.time() - t0, 1),
            }
            for k in ('test_accuracy', 'test_precision', 'test_recall', 'test_f1',
                      'test_precision_weighted', 'test_recall_weighted', 'test_f1_weighted', 'test_auc'):
                row[k] = '' if row[k] is None or (isinstance(row[k], float) and np.isnan(row[k])) \
                    else round(float(row[k]), 6)
            write_outputs(out_dir, args.model, run, size, res, args.classes, is_binary(task))
            write_category_rows(out_dir, args.model, task, run, size, res)
            write_perturb_rows(out_dir, args.model, task, run, size, res)
            new = not out_file.exists()
            with out_file.open('a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            print('RESULT', json.dumps(row))


def run_main(task, description):
    try:
        main(task, description)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
