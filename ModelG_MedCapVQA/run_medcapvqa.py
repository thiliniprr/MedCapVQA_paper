#!/usr/bin/env python3
"""
MedCapVQA (Model G) v2: train on the official training file, choose the epoch on the validation
file, test once on the test file. Best configuration (config.py): combined no-Plane captions, top 2
BioBERT layers fine-tuned, at most 10 epochs with early stopping (patience 3), the best-validation
epoch tested.

Outputs in --out (default outputs/<task>/seed_<seed>/):
  best_model.pt              weights of the best-validation epoch (+ config, class list, epoch)
  answers_dict_used.json     class list (multiclass)
  history.csv                per epoch: train loss / accuracy, validation loss / accuracy, learning rates
  test_predictions.csv       per test question: image, question, type, caption, gold, predicted, score
  test_metrics.json          accuracy, precision, recall, F1 (macro and weighted), ROC AUC, for all
                             questions and per question type (+ modality+plane+organ)
  test_metrics_by_type.csv   the per-type metrics as a table

Usage
  export MEDCAP_TASK=multiclass_noabn        # binary | multiclass | multiclass_shared | multiclass_noabn
  python run_medcapvqa.py                    # seed 1
  python run_medcapvqa.py --seed 2 --out outputs/multiclass_noabn/seed_2
  python run_medcapvqa.py --epochs 2 --limit 200     # quick check
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def read_split(path, sep):
    df = pd.read_csv(path, sep=sep, encoding='latin1', dtype=str, keep_default_na=False)
    df['Image_ID'] = df['Image_ID'].astype(str).str.strip()
    df['Question'] = df['Question'].astype(str).str.strip()
    df['Answer'] = df['Answer'].astype(str).str.strip()
    types = os.path.splitext(path)[0] + '_types.csv'       # written by prepare_splits.py
    if os.path.exists(types):
        t = pd.read_csv(types, dtype=str, keep_default_na=False)['Question_Type']
        if len(t) != len(df):
            raise SystemExit('{} has {} rows, {} has {}'.format(types, len(t), path, len(df)))
        df['qtype'] = t.values
    else:
        df['qtype'] = ''
    return df


def add_captions(df, captions, default):
    out = df.merge(captions, on='Image_ID', how='left')
    miss = int(out['Caption'].isna().sum() + (out['Caption'].fillna('').str.strip() == '').sum())
    out['Caption'] = out['Caption'].fillna('').replace('', default)
    return out, miss


def compute_metrics(gold, pred, scores, binary, classes):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    gold, pred = list(gold), list(pred)
    m = {'n': len(gold), 'accuracy': accuracy_score(gold, pred)}
    if binary:
        p, r, f, _ = precision_recall_fscore_support(gold, pred, pos_label='yes', average='binary', zero_division=0)
        m.update(precision=p, recall=r, f1=f)
        y = (np.asarray(gold) == 'yes').astype(int)
        m['auc'] = float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else float('nan')
    else:
        labels = sorted(set(gold))
        for avg, suf in (('macro', ''), ('weighted', '_weighted')):
            p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=labels, average=avg, zero_division=0)
            m.update({'precision' + suf: p, 'recall' + suf: r, 'f1' + suf: f})
        aucs = []
        g = np.asarray(gold)
        for k, c in enumerate(classes):
            y = (g == c).astype(int)
            if 0 < y.sum() < len(y):
                aucs.append(roc_auc_score(y, scores[:, k]))
        m['auc'] = float(np.mean(aucs)) if aucs else float('nan')
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


def by_type(gold, pred, scores, qtypes, binary, classes):
    qtypes = np.asarray(qtypes)
    groups = [(c, np.where(qtypes == c)[0]) for c in sorted(set(qtypes) - {''})]
    closed = np.where(np.isin(qtypes, ['modality', 'plane', 'organ']))[0]
    if len(closed) and len(closed) < len(qtypes) and len(set(qtypes[closed])) > 1:
        groups.append(('modality+plane+organ', closed))
    out = {}
    for c, idx in groups:
        out[c] = compute_metrics([gold[i] for i in idx], [pred[i] for i in idx],
                                 np.asarray(scores)[idx], binary, classes)
    return out


def predict(model, loader, device, n_classes, ft):
    import torch
    model.eval()
    outs = []
    with torch.no_grad():
        for batch in loader:
            cap, que, _ = ft.move_batch_to_device(batch, device, n_classes)
            logits = model(cap, que)
            if n_classes == 1:
                outs.append(torch.sigmoid(logits).reshape(-1).float().cpu().numpy())
            else:
                outs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(outs) if outs else np.zeros((0,))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--epochs', type=int, default=None, help='maximum epochs (config: 10)')
    p.add_argument('--patience', type=int, default=None, help='early stopping patience (config: 3)')
    p.add_argument('--out', default=None)
    p.add_argument('--limit', type=int, default=None, help='first N questions of each file (quick check)')
    p.add_argument('--workers', type=int, default=None, help='DataLoader workers (config: 2)')
    a = p.parse_args()

    import torch
    from torch.utils.data import DataLoader
    os.chdir(str(HERE))
    from config import data_config as dc, model_config as mc, TASK, IS_BINARY
    import train as ft
    from data_generator import CaptionVQADataGenerator

    if a.epochs:
        mc['num_epochs'] = a.epochs
    if a.patience:
        mc['early_stopping_patience'] = a.patience
    if a.workers is not None:
        mc['num_workers'] = a.workers
    out = Path(a.out or HERE / 'outputs' / TASK / 'seed_{}'.format(a.seed))
    out.mkdir(parents=True, exist_ok=True)
    ft.set_seed(a.seed)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # data
    sep = dc['metadata_separator']
    splits = {m: read_split(dc[m + '_metadata_path'], sep) for m in ('train', 'val', 'test')}
    if a.limit:
        splits = {m: d.head(a.limit).reset_index(drop=True) for m, d in splits.items()}
    if not os.path.isfile(dc['captions_file']):
        raise SystemExit('caption file not found: {}'.format(dc['captions_file']))
    caps = pd.read_csv(dc['captions_file'], dtype=str, keep_default_na=False)
    caps['Image_ID'] = caps['Image_ID'].astype(str).str.strip()
    caps = caps.drop_duplicates('Image_ID')[['Image_ID', 'Caption']]
    for m in splits:
        splits[m], miss = add_captions(splits[m], caps, dc['default_caption'])
        print('{}: {} questions, {} without a caption'.format(m, len(splits[m]), miss))
    print('task {} | captions {} | BioBERT: top {} layers fine-tuned | max {} epochs, patience {}'.format(
        TASK, os.path.basename(dc['captions_file']), 12 - mc['bert_freeze_layers'],
        mc['num_epochs'], mc['early_stopping_patience']))

    # classes
    if IS_BINARY:
        answers, classes = {}, ['no', 'yes']
        bad = set(pd.concat(splits.values())['Answer'].str.lower()) - {'yes', 'no'}
        if bad:
            raise SystemExit('binary files have answers other than yes/no: {}'.format(sorted(bad)[:5]))
        mc['n_classes'] = 1
    else:
        raw = json.load(open(dc['output_classes_file']))
        n = max(raw.values()) + 1
        classes = [None] * n
        for k, i in raw.items():
            if classes[i] is None or k == k.strip():
                classes[i] = k.strip()
        answers = {c: i for i, c in enumerate(classes) if c is not None}
        missing = set(pd.concat(splits.values())['Answer']) - set(answers)
        if missing:
            raise SystemExit('answers missing from {}: {}'.format(dc['output_classes_file'], sorted(missing)[:5]))
        mc['n_classes'] = n
        json.dump(answers, open(out / 'answers_dict_used.json', 'w'), indent=1)

    def ds(m):
        return CaptionVQADataGenerator(dc, mode=m, dataframe=splits[m], answers_dict=answers,
                                       n_classes=mc['n_classes'])
    train_ds, val_ds, test_ds = ds('train'), ds('val'), ds('test')
    pin = torch.cuda.is_available()
    train_ld = DataLoader(train_ds, batch_size=mc['batch_size'], num_workers=mc['num_workers'], pin_memory=pin,
                          shuffle=True, drop_last=len(train_ds) > mc['batch_size'])
    eval_ld = lambda d: DataLoader(d, batch_size=mc['batch_size'], num_workers=mc['num_workers'],
                                   pin_memory=pin, shuffle=False, drop_last=False)
    val_ld, test_ld = eval_ld(val_ds), eval_ld(test_ds)

    # model: top 2 BioBERT layers trainable (model._setup_bert_freezing), never unfrozen further
    model, loss_fn = ft.create_model_and_loss(mc, device)
    opt, sched, step_per = ft.create_optimizer_and_scheduler(model, mc, len(train_ld) * mc['num_epochs'])

    hist, best, best_ep, wait, t0 = [], -1.0, -1, 0, time.time()
    for ep in range(mc['num_epochs']):
        te = time.time()
        tr_loss, tr_acc = ft.train_epoch(model, train_ld, opt, loss_fn, device, mc, sched, step_per)
        if sched and step_per == 'epoch':
            sched.step()
        va_loss, va_acc = ft.validate_epoch(model, val_ld, loss_fn, device, mc)
        improved = va_acc > best
        if improved:
            best, best_ep, wait = va_acc, ep, 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'val_acc': va_acc,
                        'train_acc': tr_acc, 'n_classes': mc['n_classes'], 'is_binary': IS_BINARY,
                        'classes': classes, 'task': TASK, 'model_config': mc,
                        'captions_file': dc['captions_file'], 'seed': a.seed}, out / 'best_model.pt')
        else:
            wait += 1
        hist.append({'epoch': ep + 1, 'train_loss': tr_loss, 'train_acc': tr_acc, 'val_loss': va_loss,
                     'val_acc': va_acc, 'bert_lr': opt.param_groups[0]['lr'], 'head_lr': opt.param_groups[1]['lr'],
                     'best': int(improved), 'seconds': time.time() - te})
        pd.DataFrame(hist).to_csv(out / 'history.csv', index=False)
        print('epoch {:2d}: train {:.4f}  val {:.4f}{}  ({:.0f} s)'.format(
            ep + 1, tr_acc, va_acc, '  *best' if improved else '', time.time() - te))
        if wait >= mc['early_stopping_patience']:
            print('early stopping: {} epochs without a better validation accuracy'.format(wait))
            break

    # test with the best-validation weights
    ck = torch.load(out / 'best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    scores = predict(model, test_ld, device, mc['n_classes'], ft)
    td = test_ds.caption_data
    if len(td) != len(scores):
        raise SystemExit('test predictions ({}) do not match test questions ({})'.format(len(scores), len(td)))
    gold = [x.lower() if IS_BINARY else x for x in td['Answer']]
    if IS_BINARY:
        pred = ['yes' if s >= 0.5 else 'no' for s in scores]
        score_col = scores
    else:
        pred = [classes[i] for i in scores.argmax(1)]
        score_col = scores.max(1)
    metrics = {'task': TASK, 'seed': a.seed, 'best_epoch': best_ep + 1, 'epochs_trained': len(hist),
               'train_acc_at_best': hist[best_ep]['train_acc'], 'val_acc_at_best': best,
               'seconds': time.time() - t0, 'captions_file': dc['captions_file'],
               'trainable_bert_layers': 12 - mc['bert_freeze_layers'],
               'all': compute_metrics(gold, pred, scores, IS_BINARY, classes),
               'by_type': by_type(gold, pred, scores, td['qtype'].tolist(), IS_BINARY, classes)}
    json.dump(metrics, open(out / 'test_metrics.json', 'w'), indent=1)
    rows = [dict(type='all', **metrics['all'])] + [dict(type=k, **v) for k, v in metrics['by_type'].items()]
    pd.DataFrame(rows).round(6).to_csv(out / 'test_metrics_by_type.csv', index=False)
    pd.DataFrame({'Image_ID': td['Image_ID'], 'Question': td['Question'], 'Question_Type': td['qtype'],
                  'Caption': td['Caption'], 'Answer': gold, 'Predicted': pred, 'Score': score_col,
                  'Correct': [int(g == q) for g, q in zip(gold, pred)]}).to_csv(out / 'test_predictions.csv', index=False)
    print('\nbest epoch {} | train {:.4f} | val {:.4f} | TEST accuracy {:.4f}, F1 {:.4f}, AUC {:.4f}'.format(
        best_ep + 1, hist[best_ep]['train_acc'], best, metrics['all']['accuracy'], metrics['all']['f1'],
        metrics['all']['auc']))
    for k, v in metrics['by_type'].items():
        print('  {:22s} n={:4d}  accuracy {:.4f}'.format(k, v['n'], v['accuracy']))
    print('results ->', out)


if __name__ == '__main__':
    main()
