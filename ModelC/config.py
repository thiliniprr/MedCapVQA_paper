"""
Model C (AquaNet-MedRes): Med3D (MedicalNet 3D ResNet-18) image features + BioBERT question features, two BiLSTMs and a dense classifier. MedCapVQA_V2 clean training cycle.

The runner (MedCapVQA_V2/runner) sets the split files, the class count, the question-feature folder of
the data configuration and the shared training settings (AdamW, learning rate 5e-5, warm-up + cosine,
batch size 16, BCE for binary / cross-entropy with label smoothing 0.1 for multiclass). This file
holds the model's own architecture and inputs.
"""
import os

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.environ.get('MEDCAP_DATASET', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset'))   # shared features live here

data_config = {
    # set by the runner for each data configuration
    'train_metadata_path': None,
    'val_metadata_path': None,
    'test_metadata_path': None,
    'output_classes_file': None,                               # multiclass only
    'text_features_dir': None,                                 # set from text_features_pattern
    # inputs of this model: the shared features in the dataset folder (generate_features.py)
    'feat_dir': DATASET + '/3DmedFeatures518',                  # <Image_ID>.npy.npz, 512-d
    'image_feature_suffix': '.npy.npz',
    'text_features_pattern': DATASET + '/precomputedtext_{task}_official',   # <split>/<row>.npy, BioBERT
    'image_embedding_size': 512,
}

model_config = {
    'net_type': 'MedVQANet',
    'num_workers': 2,
    'image_input_size': data_config['image_embedding_size'],
    'image_lstm_n_layers': 2,
    'image_lstm_hidden_size': 512,
    'image_bidirectional': True,
    'image_lstm_dropout': 0.2,
    'text_input_size': 768,  # BioBERT
    'text_lstm_n_layers': 2,
    'text_lstm_hidden_size': 512,
    'text_bidirectional': True,
    'text_lstm_dropout': 0.2,
    # classifier: binary 256 / 128 units, multiclass 1024 / 1024 (set by the runner, as before)
    'n_dense1_units': 256,
    'n_dense2_units': 128,
    'n_classes': 1,
}
model_config['dense1_input'] = (2 if model_config['image_bidirectional'] else 1) * model_config['image_lstm_hidden_size'] + \
    (2 if model_config['text_bidirectional'] else 1) * model_config['text_lstm_hidden_size']
