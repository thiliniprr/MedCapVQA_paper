#!/usr/bin/env python3
"""
Build the binary and multiclass split files from the official VQA-Med 2019 train / validation /
test files with a Question_Type column (Image_ID, Question_Type, Question, Answer):
  All_QA_Pairs_train_with_type.csv, All_QA_Pairs_val_with_type.csv, VQAMed2019_Test_with_type.csv

  binary:     every question answered "yes" or "no" (modality and abnormality questions)
              -> <dataset>/splits_official/binary/{train,val,test}_binary_official.csv
  multiclass: every question of all four types (modality, plane, organ, abnormality), the full
              official sets. Every distinct answer of the three files is a class (multi-label
              answers such as "a#b" are one class, as in the official strict-accuracy scoring),
              so no question is dropped. Validation / test answers that never occur in training
              cannot be predicted and count as wrong; the report gives how many there are.
              -> <dataset>/splits_official/multiclass/{Train,Val,Test}_Categorical_official.csv
                 + answers_dict_multiclass_official.json
              --types / --train-classes-only reproduce the earlier modality / plane / organ set
              with training answers as classes (other questions then go to excluded_<split>.csv).
  multiclass_shared: all four question types, but only the answers that occur in train,
              validation AND test are classes; questions with any other answer are left out of
              every split (listed in excluded_<split>.csv), so every test answer was seen in training.
              -> <dataset>/splits_official/multiclass_shared/{Train,Val,Test}_Shared_official.csv
                 + answers_dict_multiclass_shared_official.json
  multiclass_noabn: as multiclass (every answer of the kept questions is a class), but the
              abnormality questions are removed except those answered yes / no; modality, plane
              and organ questions are all kept
              -> <dataset>/splits_official/multiclass_noabn/{Train,Val,Test}_NoAbn_official.csv
                 + answers_dict_multiclass_noabn_official.json

Each split file is pipe-separated with Image_ID|Question|Answer (what the model folders read;
the word "binary" in the binary file names tells them the task). The question type of every row
is written to <split file>_types.csv, which the runner reads to score each type separately.
Questions and answers are converted to plain ASCII (non-breaking spaces, curly quotes and dashes
mapped, double quotes dropped; the model folders read the files as Latin-1) with runs of whitespace collapsed; answers are
lower-cased.

Usage
  python prepare_splits.py binary
  python prepare_splits.py multiclass
  python prepare_splits.py binary --train my_train.csv --val my_val.csv --test my_test.csv
"""
import argparse
import json
import os
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runner_core as rc  # noqa: E402

SOURCES = {'train': 'All_QA_Pairs_train_with_type.csv', 'val': 'All_QA_Pairs_val_with_type.csv',
           'test': 'VQAMed2019_Test_with_type.csv'}
MULTICLASS_TYPES = ('modality', 'plane', 'organ', 'abnormality')


ASCII_MAP = {'\u00a0': ' ', '\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"',
             '\u2013': '-', '\u2014': '-', '\u2026': '...'}


def to_ascii(text):
    """Plain ASCII: the model folders read the split files as Latin-1, so a UTF-8 non-breaking space
    or curly apostrophe (e.g. "hodgkin\u2019s lymphoma") would come back garbled and no longer match
    its answer class. Known characters are mapped, accents are dropped, anything else is removed."""
    for a, b in ASCII_MAP.items():
        text = text.replace(a, b)
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    # double quotes are dropped: the data generators read the pipe files with CSV quoting, which
    # strips a leading quote but keeps one inside a field, so quoted answers would not match
    text = text.replace('"', '')
    return ' '.join(text.split())


def read_any(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        sep = '|' if '|' in f.readline() else ','
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, quoting=3 if sep == '|' else 0)
    df.columns = [c.strip() for c in df.columns]
    if 'Category' in df.columns and 'Question_Type' not in df.columns:
        df = df.rename(columns={'Category': 'Question_Type'})
    missing = {'Image_ID', 'Question_Type', 'Question', 'Answer'} - set(df.columns)
    if missing:
        sys.exit('{}: missing columns {}'.format(path, sorted(missing)))
    df = df[['Image_ID', 'Question_Type', 'Question', 'Answer']].copy()
    df['Image_ID'] = df['Image_ID'].str.strip()
    df['Question_Type'] = df['Question_Type'].str.strip().str.lower()
    changed = int((df['Question'].map(to_ascii) != df['Question']).sum() + (df['Answer'].map(to_ascii) != df['Answer']).sum())
    df['Question'] = df['Question'].map(to_ascii)
    df['Answer'] = df['Answer'].map(to_ascii).str.lower()
    if changed:
        print('  {}: {} fields converted to plain ASCII (non-breaking spaces, curly quotes, ...)'.format(
            os.path.basename(path), changed))
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', choices=['binary', 'multiclass', 'multiclass_shared', 'multiclass_noabn'])
    p.add_argument('--dataset', default=rc.DATASET)
    for m in rc.MODES:
        p.add_argument('--' + m, default=None, help='source CSV (default: <dataset>/{})'.format(SOURCES[m]))
    p.add_argument('--out-dir', default=None)
    p.add_argument('--types', nargs='+', default=list(MULTICLASS_TYPES),
                   help='multiclass question types (default: all four)')
    p.add_argument('--train-classes-only', action='store_true',
                   help='multiclass classes = training answers only; other val / test questions are left out')
    args = p.parse_args()

    t = rc.TASKS[args.task]
    out_dir = args.out_dir or t['splits_dir']
    os.makedirs(out_dir, exist_ok=True)
    src = {m: read_any(getattr(args, m) or os.path.join(args.dataset, SOURCES[m])) for m in rc.MODES}

    if args.task == 'binary':
        frames = {m: d[d['Answer'].isin(['yes', 'no'])].reset_index(drop=True) for m, d in src.items()}
        excluded = {m: d.iloc[0:0] for m, d in src.items()}
    else:
        kept = {m: d[d['Question_Type'].isin(args.types)].reset_index(drop=True) for m, d in src.items()}
        if args.task == 'multiclass_noabn':          # drop the open abnormality questions, keep yes/no ones
            for m, d in kept.items():
                drop = (d['Question_Type'] == 'abnormality') & ~d['Answer'].isin(['yes', 'no'])
                print('{:5s} {} open abnormality questions removed'.format(m, int(drop.sum())))
                kept[m] = d[~drop].reset_index(drop=True)
        pool = [kept['train']] if args.train_classes_only else list(kept.values())
        if args.task == 'multiclass_shared':        # answers present in all three splits
            classes = sorted(set(kept['train']['Answer']) & set(kept['val']['Answer'])
                             & set(kept['test']['Answer']) - {''})
            pool = [d[d['Answer'].isin(set(classes))] for d in kept.values()]
        else:
            classes = sorted(set().union(*(set(d['Answer']) for d in pool)) - {''})
        seen = set(kept['train']['Answer'])
        frames, excluded = {}, {}
        for m, d in kept.items():
            ok = d['Answer'].isin(set(classes))
            frames[m], excluded[m] = d[ok].reset_index(drop=True), d[~ok].reset_index(drop=True)
        with open(os.path.join(out_dir, t['classes_file']), 'w') as fh:
            json.dump({a: i for i, a in enumerate(classes)}, fh, indent=1)
        print('{} answer classes ({}) -> {}'.format(
            len(classes), 'answers in train, validation and test' if args.task == 'multiclass_shared'
            else 'answers seen in training' if args.train_classes_only else 'every answer of the three files',
            t['classes_file']))
        for c in args.types:
            print('  {:12s} {:5d} classes'.format(c, len(set().union(*(set(d.loc[d['Question_Type'] == c, 'Answer'])
                                                                     for d in pool)))))

    for m in rc.MODES:
        f = frames[m]
        if f.apply(lambda c: c.str.contains('|', regex=False)).any(axis=None):
            sys.exit('{}: a field contains "|"'.format(m))
        path = os.path.join(out_dir, t['files'][m])
        f[['Image_ID', 'Question', 'Answer']].to_csv(path, sep='|', index=False, quoting=3)
        f[['Question_Type']].to_csv(rc.types_path(path), index=False)
        ex_path = os.path.join(out_dir, 'excluded_{}.csv'.format(m))
        if len(excluded[m]):
            excluded[m].to_csv(ex_path, index=False)
        elif os.path.exists(ex_path):
            os.remove(ex_path)          # left over from an earlier, narrower selection
        by_type = f['Question_Type'].value_counts().to_dict()
        extra = ''
        if args.task == 'binary':
            extra = ', yes {:.1%}'.format((f['Answer'] == 'yes').mean())
        else:
            if len(excluded[m]):
                extra = ', {} left out (answer not a class: excluded_{}.csv)'.format(len(excluded[m]), m)
            if m != 'train':
                unseen = f.loc[~f['Answer'].isin(seen)]
                extra += '; {} answers never seen in training ({})'.format(
                    len(unseen), unseen['Question_Type'].value_counts().to_dict())
        print('{:5s} {:6d} questions, {:5d} images, by type {}{}'.format(
            m, len(f), f['Image_ID'].nunique(), by_type, extra))
        print('      wrote', path, '+', os.path.basename(rc.types_path(path)))

    imgs = {m: set(f['Image_ID']) for m, f in frames.items()}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        n = len(imgs[a] & imgs[b])
        if n:
            print('  warning: {} images are in both {} and {}'.format(n, a, b))


if __name__ == '__main__':
    main()
