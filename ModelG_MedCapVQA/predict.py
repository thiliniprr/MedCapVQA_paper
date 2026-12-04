#!/usr/bin/env python3
"""
Answers from a trained MedCapVQA v2 checkpoint (run_medcapvqa.py's best_model.pt).

Input: a pipe-separated file with Image_ID|Question (an Answer column is optional; with it the
accuracy is printed). Captions are read from the caption file the model was trained with (stored in
the checkpoint) unless --captions-file is given.

Usage
  python predict.py --checkpoint outputs/multiclass_noabn/seed_1/best_model.pt \
                    --questions my_questions.csv --out my_predictions.csv
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--questions', required=True, help='Image_ID|Question[|Answer], pipe-separated')
    p.add_argument('--captions-file', default=None)
    p.add_argument('--out', default='predictions.csv')
    a = p.parse_args()
    import torch
    from torch.utils.data import DataLoader
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    os.environ['MEDCAP_TASK'] = ck['task']
    os.chdir(str(HERE))
    from config import data_config as dc
    import train as ft
    from data_generator import CaptionVQADataGenerator
    from run_medcapvqa import predict
    mc = ck['model_config']
    binary, classes = ck['is_binary'], ck['classes']
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    q = pd.read_csv(a.questions, sep='|', encoding='latin1', dtype=str, keep_default_na=False)
    q['Image_ID'] = q['Image_ID'].str.strip()
    has_gold = 'Answer' in q.columns
    if not has_gold:
        q['Answer'] = 'yes' if binary else next(c for c in classes if c is not None)   # placeholder label
    caps = pd.read_csv(a.captions_file or ck['captions_file'], dtype=str, keep_default_na=False)
    caps['Image_ID'] = caps['Image_ID'].str.strip()
    q = q.merge(caps.drop_duplicates('Image_ID')[['Image_ID', 'Caption']], on='Image_ID', how='left')
    q['Caption'] = q['Caption'].fillna('').replace('', dc['default_caption'])

    answers = {} if binary else {c: i for i, c in enumerate(classes) if c is not None}
    ds = CaptionVQADataGenerator(dc, mode='test', dataframe=q, answers_dict=answers, n_classes=ck['n_classes'])
    model, _ = ft.create_model_and_loss(mc, device)
    model.load_state_dict(ck['model_state_dict'])
    s = predict(model, DataLoader(ds, batch_size=mc['batch_size'], shuffle=False), device, ck['n_classes'], ft)
    out = ds.caption_data[['Image_ID', 'Question', 'Caption']].copy()
    if binary:
        out['Predicted'], out['Score'] = np.where(s >= 0.5, 'yes', 'no'), s
    else:
        out['Predicted'], out['Score'] = [classes[i] for i in s.argmax(1)], s.max(1)
    if has_gold:
        out['Answer'] = ds.caption_data['Answer'].str.lower() if binary else ds.caption_data['Answer']
        print('accuracy {:.4f} on {} questions'.format((out['Answer'] == out['Predicted']).mean(), len(out)))
    out.to_csv(a.out, index=False)
    print('{} predictions -> {}'.format(len(out), a.out))


if __name__ == '__main__':
    main()
