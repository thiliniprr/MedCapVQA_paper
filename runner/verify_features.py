#!/usr/bin/env python3
"""
Check the shared features in the dataset folder (runner_core.FEATURE_DIRS) used by Models A-E and G against the official split files of every data configuration:
  image features   one file for every image of the split files (A-E)
  question features (B-E) one file per split row, and - because they are indexed by the row of the split
                   file - a sample of rows is encoded again with BioBERT (CPU) and compared with the stored
                   file: a mismatch means the features were made with other split files
  Model G          the cached Qwen2-VL vectors match the rows of the split files (valid_indices.json, labels)

Usage: python verify_features.py [A B C D E G] [--sample 8] [--no-bert]
Exit code 1 if any check fails.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner_core as rc  # noqa: E402

IMG = {'A': ('vgg19', '.npz'), 'B': ('vgg19', '.npz'), 'C': ('med3d', '.npy.npz'), 'D': ('med3d', '.npy.npz'),
       'E': ('vit_pixels', '.pt')}
FD = rc.FEATURE_DIRS                    # shared feature folders in the dataset folder
BERT = os.environ.get('MEDCAP_BERT', 'dmis-lab/biobert-base-cased-v1.2')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('models', nargs='*', default=list('ABCDEG'))
    p.add_argument('--root', default=rc.DEFAULT_ROOT)
    p.add_argument('--sample', type=int, default=8, help='questions per split re-encoded with BioBERT')
    p.add_argument('--no-bert', action='store_true')
    a = p.parse_args()
    splits = {t: rc.load_pooled(rc.split_paths(t))[0] for t in rc.TASKS
              if all(os.path.exists(x) for x in rc.split_paths(t).values())}   # radimagenet: once prepared
    bad = []
    tok = bert = None
    if not a.no_bert and any(m in 'BCDE' for m in a.models):
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok, bert = AutoTokenizer.from_pretrained(BERT), AutoModel.from_pretrained(BERT).eval()
    rng = np.random.RandomState(0)
    for m in a.models:
        if m not in IMG and m != 'G':
            continue
        if m in IMG:
            sub, suf = IMG[m]
            ids = sorted(set().union(*[set(p['Image_ID']) for p in splits.values()]))
            miss = [i for i in ids if not os.path.exists(os.path.join(FD[sub], i + suf))]
            ok = not miss
            print('{} image features ({}): {} of {} split images{}'.format(
                m, sub, len(ids) - len(miss), len(ids), '' if ok else '  MISSING e.g. ' + ', '.join(miss[:3])))
            bad += [] if ok else ['{} image'.format(m)]
        for t, pooled in splits.items():
            if m in 'BCDE':
                for mode in rc.MODES:
                    rows = pooled[pooled['source'] == mode]
                    d = os.path.join(FD['text'].format(task=t), mode)
                    have = [os.path.exists(os.path.join(d, '{}.npy'.format(k))) for k in range(len(rows))]
                    extra = len([f for f in os.listdir(d) if f.endswith('.npy')]) - sum(have) if os.path.isdir(d) else 0
                    msg = '{} text {:17s} {:5s}: {} of {} rows'.format(m, t, mode, sum(have), len(rows))
                    ok = all(have) and extra == 0
                    if not ok:
                        msg += '  MISMATCH ({} missing, {} extra files)'.format(len(have) - sum(have), extra)
                    elif bert is not None:
                        import torch
                        ks = rng.choice(len(rows), size=min(a.sample, len(rows)), replace=False)
                        qs = rows['Question'].astype(str).str.strip().iloc[ks].tolist()
                        with torch.no_grad():
                            enc = tok(qs, padding='max_length', truncation=True, max_length=256, return_tensors='pt')
                            new = bert(**enc).last_hidden_state.numpy()
                        n_tok = enc['attention_mask'].sum(1).numpy()
                        cos = []
                        for j, k in enumerate(ks):
                            # the question's own tokens only (padding would make different questions look alike)
                            old = np.load(os.path.join(d, '{}.npy'.format(k))).astype(np.float32)[:n_tok[j]].ravel()
                            cur = new[j, :n_tok[j]].ravel()
                            cos.append(float(old @ cur / (np.linalg.norm(old) * np.linalg.norm(cur) + 1e-9)))
                        msg += ', BioBERT re-encoding: min cosine {:.4f}'.format(min(cos))
                        if min(cos) < 0.999:
                            ok = False
                            msg += '  NOT THE SAME QUESTIONS (features made with other split files)'
                    print(msg)
                    bad += [] if ok else ['{} text {} {}'.format(m, t, mode)]
            if m == 'G':
                c = FD['qwen2vl'].format(task=t)
                try:
                    valid = json.load(open(os.path.join(c, 'valid_indices.json')))
                    import torch
                    msgs = []
                    ok = True
                    for mode in rc.MODES:
                        n = len(pooled[pooled['source'] == mode])
                        x = torch.load(os.path.join(c, mode, 'features.pt'), map_location='cpu')
                        v = valid[mode]
                        good = len(x) == len(v) and (not v or max(v) < n)
                        ok &= good and len(v) >= 0.99 * n
                        msgs.append('{} {}/{}'.format(mode, len(v), n))
                    print('G cache {:17s}: {}{}'.format(t, ', '.join(msgs), '' if ok else '  MISMATCH'))
                except Exception as e:
                    ok = False
                    print('G cache {:17s}: MISSING or unreadable ({})'.format(t, e))
                bad += [] if ok else ['G {}'.format(t)]
    print()
    if bad:
        print('PROBLEMS: ' + '; '.join(bad))
        print('Regenerate those with generate_features.py (Model G: run_<configuration>.py --model G --prepare-only).')
        sys.exit(1)
    print('All checked features match the split files.')


if __name__ == '__main__':
    main()
