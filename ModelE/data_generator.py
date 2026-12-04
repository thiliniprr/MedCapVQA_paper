import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class DataGenerator(Dataset):
    """(ViT pixel tensor of the image, BioBERT question features, label), loaded into memory.
    Question features are indexed by the row of the split file (<text_features_dir>/<mode>/<row>.npy).
    Binary: yes -> 0, no -> 1 (as before). V2 fixes: rows with missing features are skipped (the
    original raised an error), unknown answers are skipped instead of becoming class 0, binary needs no
    class file."""

    def __init__(self, data_config, mode='train'):
        super().__init__()
        meta = data_config['train_metadata_path'] if mode == 'train' else data_config['val_metadata_path']
        df = pd.read_csv(meta, sep='|', encoding='latin1', dtype=str, keep_default_na=False)
        self.image_feat_dir = data_config['feat_dir']
        self.text_feat_dir = os.path.join(data_config['text_features_dir'], mode)
        self.is_binary = 'binary' in os.path.basename(data_config['train_metadata_path']).lower()
        answers = None
        if not self.is_binary:
            with open(data_config['output_classes_file']) as f:
                answers = json.load(f)
        self.cached_image, self.cached_text, self.cached_label = [], [], []
        self.kept_idx = []   # split-file rows, in item order (runner)
        img_cache, skipped = {}, 0
        for idx in range(len(df)):
            fname = str(df['Image_ID'].iloc[idx]).strip()
            img_path = os.path.join(self.image_feat_dir, fname + '.pt')
            txt_path = os.path.join(self.text_feat_dir, '{}.npy'.format(idx))
            ans = str(df['Answer'].iloc[idx]).strip()
            if not (os.path.exists(img_path) and os.path.exists(txt_path)) or \
                    (not self.is_binary and ans not in answers):
                skipped += 1
                continue
            if fname not in img_cache:
                img_cache[fname] = torch.load(img_path, map_location='cpu').half()   # float16 in memory (as on disk)
            self.cached_image.append(img_cache[fname])
            self.cached_text.append(torch.from_numpy(np.load(txt_path)).half())   # cast to float32 per batch
            if self.is_binary:
                self.cached_label.append(torch.tensor(0.0 if ans.lower() in ['yes', '1', 'true'] else 1.0))
            else:
                self.cached_label.append(torch.tensor(answers[ans], dtype=torch.long))
            self.kept_idx.append(idx)
        print('[{}] {} questions loaded into memory, {} skipped'.format(mode, len(self.cached_label), skipped))

    def __getitem__(self, idx):
        return self.cached_image[idx], self.cached_text[idx], self.cached_label[idx]

    def __len__(self):
        return len(self.cached_label)


def collate_fn(batch):
    imgs, txts, labels = zip(*batch)
    return torch.stack(imgs), torch.stack(txts), torch.stack(labels)
