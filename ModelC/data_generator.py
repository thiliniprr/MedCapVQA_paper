import json
import os

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class DataGenerator(Dataset):
    """(image feature, BioBERT question features, label), all loaded into memory.
    Question features are indexed by the row of the split file (<text_features_dir>/<mode>/<row>.npy).
    Binary: yes -> 0, no -> 1 (as before). V2: image-feature suffix from the config; binary needs no
    class file; rows without features are skipped (the runner checks the same files)."""

    def __init__(self, config, mode='train'):
        self.metadata = pd.read_csv(config['train_metadata_path'] if mode == 'train' else config['val_metadata_path'],
                                    sep='|', encoding='latin1', dtype=str, keep_default_na=False)
        self.image_feat_dir = config['feat_dir']
        self.suffix = config.get('image_feature_suffix', '.npz')
        self.text_feat_dir = os.path.join(config['text_features_dir'], mode)
        self.is_binary = 'binary' in os.path.basename(config['train_metadata_path']).lower()
        if not self.is_binary:
            with open(config['output_classes_file']) as f:
                self.answers_dict = json.load(f)
        self.image_features, self.text_features, self.labels = [], [], []
        self.kept_idx = []   # split-file rows, in item order (runner)
        img_cache, skipped = {}, 0
        for idx in range(len(self.metadata)):
            row = self.metadata.iloc[idx]
            image_id = str(row['Image_ID']).strip()
            img_path = os.path.join(self.image_feat_dir, image_id + self.suffix)
            txt_path = os.path.join(self.text_feat_dir, '{}.npy'.format(idx))
            if not (os.path.exists(img_path) and os.path.exists(txt_path)):
                skipped += 1
                continue
            label = self._process_label(row['Answer'])
            if label is None:
                skipped += 1
                continue
            if image_id not in img_cache:
                z = np.load(img_path)
                img_cache[image_id] = torch.tensor(np.asarray(z[z.files[0]]), dtype=torch.float32)
            self.image_features.append(img_cache[image_id])
            # stored as float16 (as on disk) to halve the memory; the runner casts batches to float32
            self.text_features.append(torch.from_numpy(np.load(txt_path)).half())
            self.labels.append(label)
            self.kept_idx.append(idx)
        print('{}: {} questions loaded, {} skipped (missing features or unknown answer)'.format(
            mode, len(self.labels), skipped))

    def _process_label(self, answer_text):
        if self.is_binary:
            return torch.tensor(0 if str(answer_text).lower().strip() in ['yes', '1', 'true'] else 1)
        answer_text = str(answer_text).strip()
        if answer_text in self.answers_dict:
            return torch.tensor(self.answers_dict[answer_text], dtype=torch.long)
        return None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.image_features[idx], self.text_features[idx], self.labels[idx]


def collate_fn(batch):
    """Stack (pad) image features, stack the fixed-length question features and the labels."""
    imgs, txts, labels = zip(*batch)
    imgs = [i.squeeze(0) if i.dim() == 3 else i for i in imgs]
    imgs = torch.stack(imgs) if imgs[0].dim() == 1 else pad_sequence(imgs, batch_first=True)
    return imgs, torch.stack(txts), torch.stack(labels)
