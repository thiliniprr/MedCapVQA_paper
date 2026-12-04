#!/usr/bin/env python3
"""
Evaluate one saved model (a checkpoint written by run_<configuration>.py --save-best, or a shared pretrained
model: <model folder>/best_models/<configuration>.pt) on chosen splits of a data configuration, in evaluation
mode (no dropout), with the runner's data loading, decoding and metrics. Model letters as in the paper
(F = MedCapVQA, G = frozen VLM).

  --task       configuration to evaluate on (binary, multiclass, multiclass_shared, multiclass_noabn, radext)
  --trained-on configuration the model was trained on (default: --task); radext uses binary models
  --splits     e.g. train,val,test (radext: test)

Written to <out>/<task>/<MODEL>/eval/:
  <split>_predictions.csv   pooled_row, question_type, gold, pred   (BLEU / BERTScore: score_final.py)
  metrics.csv               split, category (all, modality, ...), n, accuracy, precision, recall, f1, auc
Model G (frozen Qwen2-VL): the features are standardised with the training-split statistics stored in the
checkpoint, so an external test set is scaled exactly as in training. Model F (MedCapVQA): the caption file is
the one the model was trained with if it exists, else --captions-file, else the repository default
(ModelF_MedCapVQA/MedCapVQA/data/medgemma_captions_structured_combined_noplane.csv).

Usage: python evaluate_saved.py --task multiclass --model F --checkpoint <path>/multiclass.pt --splits test
       python evaluate_saved.py --task binary --model A --checkpoint <path>/binary.pt
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runner_core as rc  # noqa: E402


def load_classes(args, pooled):
    if rc.is_binary(args.task):
        args.classes, args.n_classes, args.answers_dict, args.classes_file = ['no', 'yes'], 1, {}, None
        bad = set(pooled['answer_norm']) - {'yes', 'no'}
        if bad:
            sys.exit('binary split has other answers: {}'.format(sorted(bad)[:5]))
        return
    args.classes_file = str(Path(args.paths['train']).parent / rc.TASKS[args.task]['classes_file'])
    with open(args.classes_file) as f:
        args.answers_dict = json.load(f)
    n = max(args.answers_dict.values()) + 1
    args.classes = [None] * n
    for a, i in args.answers_dict.items():
        if args.classes[i] is None or a == a.strip():
            args.classes[i] = a.strip()
    args.n_classes = n


def restandardise(adapter, stats):
    """G: undo the standardisation of prepare() and apply the training statistics of the checkpoint."""
    import torch
    from torch.utils.data import TensorDataset
    cur = getattr(adapter, 'feature_stats', None)
    if not stats or cur is None:
        return
    x, y = adapter.ds.tensors
    raw = x * cur['std'] + cur['mean']
    adapter.ds = TensorDataset((raw - stats['mean'].float()) / stats['std'].float(), y)
    adapter.feature_stats = stats
    print('G: features standardised with the training statistics of the checkpoint')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=sorted(rc.TASKS))
    p.add_argument('--trained-on', default=None, choices=sorted(rc.TASKS))
    p.add_argument('--model', required=True, choices=sorted(rc.MODELS))
    p.add_argument('--checkpoint', default=None, help='default <root>/<model folder>/best_models/<trained-on>.pt')
    p.add_argument('--splits', default='train,val,test')
    p.add_argument('--root', default=rc.DEFAULT_ROOT)
    p.add_argument('--out', default=os.path.join(rc.DEFAULT_ROOT, 'results', 'eval'))
    p.add_argument('--captions-file', default=None, help='Model F: caption file (see above)')
    p.add_argument('--batch-size', type=int, default=32, help='evaluation batch size')
    a = p.parse_args()
    import torch
    trained_on = a.trained_on or a.task
    ckpt = a.checkpoint or os.path.join(a.root, rc.MODELS[a.model], 'best_models', trained_on + '.pt')
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    extra = ck.get('extra') or {}
    print('checkpoint {}: model {}, trained on {}, epoch {}, val acc {:.4f}'.format(
        ckpt, ck['model'], ck['task'], ck['best_epoch'], ck['val_acc']))
    # the model is recognised from the checkpoint contents: checkpoints written before the switch to the paper
    # letters call MedCapVQA 'G' and the frozen VLM 'F'
    kind = 'F' if 'captions_file' in extra else 'G' if 'feature_standardisation' in extra else ck['model']
    if kind != ck['model']:
        print('note: checkpoint letter {} is Model {} in the paper letters'.format(ck['model'], kind))
    if kind != a.model or ck['task'] != trained_on:
        sys.exit('checkpoint is Model {} / {}, expected {} / {}'.format(kind, ck['task'], a.model, trained_on))
    if rc.is_binary(a.task) != rc.is_binary(trained_on):
        sys.exit('binary and multiclass do not mix')

    args = argparse.Namespace(task=a.task, model=a.model, root=a.root, max_epochs=1, caption_variant='normal',
                              variant_seed=1234, test_perturb='', g_trainable_layers=None, captions_file=None)
    rc.SHARED['batch_size'] = a.batch_size
    args.paths = rc.split_paths(a.task)
    pooled, counts = rc.load_pooled(args.paths)
    load_classes(args, pooled)
    if a.model == 'F':
        args.captions_file = rc.TASKS[a.task].get('captions_file') if a.task != trained_on else None
        default = os.path.join(a.root, rc.MODELS['F'], 'data', rc.CAPTION_NAME)
        for c in (args.captions_file, a.captions_file, extra.get('captions_file'), default):
            if c and os.path.isfile(c):
                args.captions_file = os.path.abspath(c)
                break
        else:
            sys.exit('no caption file found; give --captions-file (see README: Captions)')
        print('F: captions from', args.captions_file)
        args.g_trainable_layers = 12 - int(extra.get('bert_freeze_layers', 12 - rc.G_DEFAULT_TRAINABLE_LAYERS))
    print('{}: {} questions {}'.format(a.task, sum(counts.values()), counts))

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model_dir = Path(a.root) / rc.MODELS[a.model]
    sys.path.insert(0, str(model_dir))
    os.chdir(str(model_dir))
    adapter = rc.make_adapter(a.model, args, pooled)
    adapter.prepare()
    if os.environ.get('MEDCAP_NUM_WORKERS') and hasattr(adapter, 'mc'):
        adapter.mc['num_workers'] = int(os.environ['MEDCAP_NUM_WORKERS'])
    if a.model == 'G':
        restandardise(adapter, extra.get('feature_standardisation'))
    trainer = adapter.build(rc.rows_of(pooled, 'train'))
    trainer.model.load_state_dict(ck['state_dict'])

    out = Path(a.out) / a.task / a.model / 'eval'
    out.mkdir(parents=True, exist_ok=True)
    rows_out = []
    binary = adapter.binary
    for split in a.splits.split(','):
        rows = rc.rows_of(pooled, split)
        loader, kept = trainer.eval_loader(rows)
        outs, labels, _ = rc.predict(trainer, loader, binary)
        gold, pred, scores = rc.decode(outs, labels, kept, pooled, binary, adapter.classes)
        qtypes = pooled.loc[kept, 'qtype'].tolist()
        pd.DataFrame({'pooled_row': kept, 'question_type': qtypes, 'gold': gold, 'pred': pred}).to_csv(
            out / '{}_predictions.csv'.format(split), index=False)
        m = rc.compute_metrics(gold, pred, binary)
        m['auc'] = rc.compute_auc(gold, scores, binary, adapter.classes)
        cats = [dict(m, category='all', n=len(gold))] + rc.category_metrics(gold, pred, scores, qtypes, binary,
                                                                          adapter.classes)
        for c in cats:
            rows_out.append({'model': a.model, 'task': a.task, 'trained_on': trained_on, 'split': split,
                             'category': c['category'], 'n': c['n'],
                             **{k: round(float(c[k]), 6) for k in ('accuracy', 'precision', 'recall', 'f1', 'auc')
                                if c.get(k) is not None}})
        missing = len(rows) - len(kept)
        print('{} {}: accuracy {:.4f} on {} questions{}'.format(a.model, split, m['accuracy'], len(gold),
              '' if not missing else ' ({} without inputs)'.format(missing)))
    pd.DataFrame(rows_out).to_csv(out / 'metrics.csv', index=False)
    with open(out / 'checkpoint.json', 'w') as f:
        json.dump({'checkpoint': ckpt, 'trained_on': trained_on, 'best_epoch': int(ck['best_epoch']),
                   'val_acc_at_selection': float(ck['val_acc'])}, f, indent=1)
    print('->', out)


if __name__ == '__main__':
    main()
