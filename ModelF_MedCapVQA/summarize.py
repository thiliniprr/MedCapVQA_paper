#!/usr/bin/env python3
"""Mean +/- SE over seeds of the MedCapVQA v2 results (results/<task>/seed_*/test_metrics.json).

Usage: python summarize.py --results results      -> results/summary.csv, results/summary.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ['binary', 'multiclass', 'multiclass_shared', 'multiclass_noabn']
TYPES = ['all', 'modality', 'plane', 'organ', 'modality+plane+organ', 'abnormality']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', default='results')
    a = p.parse_args()
    root = Path(a.results)
    rows = []
    for f in sorted(root.glob('*/seed_*/test_metrics.json')):
        m = json.load(open(f))
        base = {k: m[k] for k in ('task', 'seed', 'best_epoch', 'epochs_trained', 'train_acc_at_best',
                                  'val_acc_at_best', 'seconds')}
        for t, v in [('all', m['all'])] + list(m['by_type'].items()):
            rows.append(dict(base, type=t, **{k: v[k] for k in ('n', 'accuracy', 'precision', 'recall', 'f1', 'auc')}))
    if not rows:
        raise SystemExit('no test_metrics.json under {}'.format(root))
    d = pd.DataFrame(rows)
    keys = ['train_acc_at_best', 'val_acc_at_best', 'accuracy', 'precision', 'recall', 'f1', 'auc', 'best_epoch']
    g = d.groupby(['task', 'type'])
    s = g[keys].mean().add_suffix('_mean').join(g[keys].sem().add_suffix('_se')).join(g['seed'].count().rename('seeds')) \
        .join(g['n'].first()).reset_index()
    s['task'] = pd.Categorical(s['task'], [t for t in ORDER if t in set(s['task'])])
    s['type'] = pd.Categorical(s['type'], [t for t in TYPES if t in set(s['type'])] +
                               sorted(set(s['type']) - set(TYPES)))
    s = s.sort_values(['task', 'type'])
    s.round(5).to_csv(root / 'summary.csv', index=False)
    f = lambda r, k: '{:.3f} ± {:.3f}'.format(r[k + '_mean'], r[k + '_se']) if not np.isnan(r[k + '_se']) \
        else '{:.3f}'.format(r[k + '_mean'])
    md = ['# MedCapVQA v2 (combined no-Plane captions, top 2 BioBERT layers): test results', '',
          'Official VQA-Med 2019 files; best-validation epoch tested; mean ± SE over seeds.', '',
          '| Data configuration | Question type | n | Seeds | Train acc. | Val. acc. | Test acc. | Precision | Recall | F1 | AUC | Best epoch |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in s.iterrows():
        md.append('| {} | {} | {} | {} | {} | {} | **{}** | {} | {} | {} | {} | {:.1f} |'.format(
            r['task'], r['type'], int(r['n']), int(r['seeds']), f(r, 'train_acc_at_best'), f(r, 'val_acc_at_best'),
            f(r, 'accuracy'), f(r, 'precision'), f(r, 'recall'), f(r, 'f1'), f(r, 'auc'), r['best_epoch_mean']))
    (root / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
