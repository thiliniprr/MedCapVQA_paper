import os

import numpy as np
import torch
from torch.utils.data.dataset import Dataset

from utils import load_answers_dict, load_vectors, read_metadata


class DataGenerator(Dataset):
    """(VGG-19 image vector, FastText vectors of the question words, label).
    Binary: yes -> 0, no -> 1 (as before). V2: binary needs no class file; empty questions (no word
    in the FastText vocabulary) get one zero vector."""

    def __init__(self, data_config, mode='train'):
        super(DataGenerator, self).__init__()
        self.meta_file = data_config['train_metadata_path'] if mode == 'train' else data_config['val_metadata_path']
        self.feat_dir = data_config['feat_dir']
        self.image_fnames, self.qs, self.ans = read_metadata(self.meta_file)
        self.word_embeddings = load_vectors(data_config['pre_trained_word_embeddings_file'])
        self.is_binary = 'binary' in os.path.basename(self.meta_file).lower()
        self.answers_dict = None if self.is_binary else load_answers_dict(data_config['output_classes_file'])
        self.kept_idx = list(range(len(self.qs)))   # split-file rows, in item order (runner)

    def __getitem__(self, item):
        image_feat = self.load_image_features(item)
        question_embedding = self.get_word_embeddings(str(self.qs[item]))
        answer_text = str(self.ans[item])
        if self.is_binary:
            label = 0 if answer_text.strip().lower() == 'yes' else 1
        else:
            label = self.answers_dict[answer_text]
        return image_feat, question_embedding, label

    def load_image_features(self, idx):
        data = np.load(os.path.join(self.feat_dir, str(self.image_fnames[idx]).strip() + '.npz'))
        return data[data.files[0]].astype(np.float32)

    def get_word_embeddings(self, input_text):
        words = input_text.split(' ')
        words[-1] = words[-1][:-1]  # removing '?' from the question
        emb = [self.word_embeddings[w] for w in words if w in self.word_embeddings]
        if not emb:
            return np.zeros((1, 300), dtype=np.float32)
        return np.asarray(emb, dtype=np.float32)

    def __len__(self):
        return len(self.qs)


def collate_fn(batch):
    """Stack the image vectors, zero-pad the question word sequences (batch size > 1)."""
    imgs, txts, labels = zip(*batch)
    imgs = torch.stack([torch.as_tensor(np.asarray(i).reshape(-1), dtype=torch.float32) for i in imgs])
    L = max(len(t) for t in txts)
    pad = torch.zeros(len(txts), L, txts[0].shape[-1], dtype=torch.float32)
    for k, t in enumerate(txts):
        pad[k, :len(t)] = torch.as_tensor(t)
    return imgs, pad, torch.as_tensor(labels)
