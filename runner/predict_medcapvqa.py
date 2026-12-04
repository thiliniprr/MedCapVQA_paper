#!/usr/bin/env python3
"""
Answer your own questions with a saved MedCapVQA model (Model F): a checkpoint written by
run_<configuration>.py --model F --save-best, or a shared pretrained model (best_models/<configuration>.pt).

Input
  --questions  pipe-separated file Image_ID|Question (an Answer column is optional; with it the accuracy
               is printed)
  --captions-file  captions of those images (Image_ID, Caption), made with generate_captions.py and
               generate_structured_captions.py (the *_combined_noplane.csv file); default: the VQA-Med
               captions in ModelF_MedCapVQA/MedCapVQA/data/
  --classes-file   multiclass models: the answers_dict_*.json of the configuration the model was trained on
               (written by prepare_splits.py); default: <dataset>/splits_official/<configuration>/

Usage
  python predict_medcapvqa.py --checkpoint best_models/multiclass_noabn.pt --questions my_questions.csv \\
                              --captions-file my_captions_combined_noplane.csv --out my_answers.csv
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--questions', required=True, help='Image_ID|Question[|Answer], pipe-separated')
    p.add_argument('--captions-file', default=None)
    p.add_argument('--classes-file', default=None, help='multiclass: answers_dict_*.json of the configuration')
    p.add_argument('--root', default=rc.DEFAULT_ROOT)
    p.add_argument('--out', default='predictions.csv')
    p.add_argument('--batch-size', type=int, default=32)
    a = p.parse_args()
    a.questions, a.out = os.path.abspath(a.questions), os.path.abspath(a.out)

    import torch
    from torch.utils.data import DataLoader
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    extra = ck.get('extra') or {}
    if 'captions_file' not in extra:
        sys.exit('{} is not a MedCapVQA (Model F) checkpoint'.format(a.checkpoint))
    task = ck['task']
    binary = rc.is_binary(task)
    print('checkpoint: MedCapVQA trained on {}, best epoch {}, validation accuracy {:.4f}'.format(
        task, ck['best_epoch'], ck['val_acc']))

    caps_file = a.captions_file or os.path.join(a.root, rc.MODELS['F'], 'data', rc.CAPTION_NAME)
    caps = pd.read_csv(caps_file, dtype=str, keep_default_na=False)
    caps['Image_ID'] = caps['Image_ID'].str.strip()
    q = pd.read_csv(a.questions, sep='|', encoding='latin1', dtype=str, keep_default_na=False)
    q['Image_ID'] = q['Image_ID'].str.strip()
    has_gold = 'Answer' in q.columns

    if binary:
        classes, answers = ['no', 'yes'], {}
    else:
        cf = a.classes_file or os.path.join(rc.TASKS[task]['splits_dir'], rc.TASKS[task]['classes_file'])
        with open(cf) as f:
            answers = {k.strip(): v for k, v in json.load(f).items()}
        classes = [None] * (max(answers.values()) + 1)
        for k, v in answers.items():
            classes[v] = classes[v] or k
    if has_gold:
        q['Answer'] = q['Answer'].str.strip().str.lower()
    q['Answer_in'] = q['Answer'] if has_gold else ('yes' if binary else next(c for c in classes if c))
    if not binary:     # answers the model cannot output are scored as wrong, but still predicted
        q.loc[~q['Answer_in'].isin(answers), 'Answer_in'] = next(c for c in classes if c)
    q = q.merge(caps.drop_duplicates('Image_ID')[['Image_ID', 'Caption']], on='Image_ID', how='left')
    missing = int(q['Caption'].isna().sum())
    if missing:
        print('WARNING: {} questions have no caption -> default caption'.format(missing))
    q['Caption'] = q['Caption'].fillna('').replace('', 'Medical image showing anatomical structures.')

    model_dir = Path(a.root) / rc.MODELS['F']
    os.environ['MEDCAP_TASK'] = task
    sys.path.insert(0, str(model_dir))
    os.chdir(str(model_dir))
    from config import data_config as dc, model_config as mc  # noqa: E402
    import train as ft  # noqa: E402
    from data_generator import CaptionVQADataGenerator  # noqa: E402
    mc = dict(mc)
    mc.update(ck.get('model_config') or {})
    mc['is_binary'], mc['n_classes'] = binary, 1 if binary else len(classes)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model, _ = ft.create_model_and_loss(mc, device)
    model.load_state_dict(ck['state_dict'])
    model.eval()

    df = q[['Image_ID', 'Question', 'Caption']].copy()
    df['Answer'] = q['Answer_in'].values
    df['row'] = np.arange(len(df))
    ds = CaptionVQADataGenerator(dc, mode='val', dataframe=df, answers_dict=answers, n_classes=mc['n_classes'])
    outs = []
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=a.batch_size, shuffle=False):
            cap, que, _ = ft.move_batch_to_device(b, device, mc['n_classes'])
            outs.append(model(cap, que).float().cpu())
    s = torch.cat(outs).numpy()
    out = ds.caption_data[['row', 'Image_ID', 'Question', 'Caption']].copy()
    if binary:
        prob = 1 / (1 + np.exp(-s.reshape(-1)))
        out['Predicted'], out['Score'] = np.where(prob > 0.5, 'yes', 'no'), prob
    else:
        z = np.exp(s - s.max(1, keepdims=True))
        prob = z / z.sum(1, keepdims=True)
        out['Predicted'], out['Score'] = [classes[i] for i in prob.argmax(1)], prob.max(1)
    if has_gold:
        out['Answer'] = q['Answer'].values[out['row'].astype(int).values]
        print('accuracy {:.4f} on {} questions'.format((out['Answer'] == out['Predicted']).mean(), len(out)))
    out.drop(columns='row').to_csv(a.out, index=False)
    print('{} answers -> {}'.format(len(out), a.out))


if __name__ == '__main__':
    main()
