import io
import json

import numpy as np
import pandas as pd


_VECTORS = {}


def load_vectors(embedding_file):
    """{word: float32 vector}. V2: numpy arrays instead of Python lists (about 10x less memory) and
    loaded once per process (the three splits share it); the values are the same."""
    if embedding_file in _VECTORS:
        return _VECTORS[embedding_file]
    fin = io.open(embedding_file, 'r', encoding='utf-8', newline='\n', errors='ignore')
    data = {}
    for line in fin:
        tokens = line.rstrip().split(' ')
        if len(tokens) < 3:          # header line (count, dimension)
            continue
        data[tokens[0]] = np.asarray(tokens[1:], dtype=np.float32)
    _VECTORS[embedding_file] = data
    return data


def read_metadata(csv_file_path):
    csv_data = pd.read_csv(csv_file_path, encoding='latin1', sep='|', dtype=str, keep_default_na=False)
    return list(csv_data['Image_ID']), list(csv_data['Question']), list(csv_data['Answer'])


def load_answers_dict(answers_dict_file):
    with open(answers_dict_file) as f:
        return json.load(f)
