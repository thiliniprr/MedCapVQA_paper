"""
Model E (AquaNet-ViT): ViT-B/16 (fine-tuned) on the image + BioBERT question features with a BiLSTM,
cross-modal attention and a classifier. MedCapVQA_V2 clean training cycle.

The runner (MedCapVQA_V2/runner) sets the split files, the class count, the question-feature folder of
the data configuration and the shared training settings (AdamW, learning rate 5e-5 for the new layers
and 2e-5 for the pretrained ViT, warm-up + cosine, batch size 16, BCE for binary / cross-entropy with
label smoothing 0.1 for multiclass). This file holds the model's own architecture and inputs.
"""
import os

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.environ.get('MEDCAP_DATASET', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset'))   # shared features live here

data_config = {
    # set by the runner for each data configuration
    'train_metadata_path': None,
    'val_metadata_path': None,
    'test_metadata_path': None,
    'output_classes_file': None,                                   # multiclass only
    'text_features_dir': None,                                     # set from text_features_pattern
    # inputs of this model: the shared features in the dataset folder (generate_features.py)
    'feat_dir': DATASET + '/MedViT_Image_Features',                # <Image_ID>.pt, (3, 224, 224) ViT input
    'text_features_pattern': DATASET + '/precomputedtext_{task}_official',   # <split>/<row>.npy, BioBERT
    'max_text_length': 256,
    'bert_model': 'dmis-lab/biobert-base-cased-v1.2',
}

model_config = {
    'net_type': 'MedVQANet_ViT',
    'num_workers': 0,
    # vision: the pretrained ViT is fine-tuned (its parameters get the backbone learning rate)
    'use_pretrained_vit': True,
    'use_raw_images': True,
    'vit_model_name': 'google/vit-base-patch16-224',
    'image_input_size': 768,
    'image_size': 224,
    'patch_size': 16,
    # text
    'text_input_size': 768,
    'text_lstm_n_layers': 2,
    'text_lstm_hidden_size': 512,
    'text_bidirectional': True,
    'text_lstm_dropout': 0.2,
    # cross-modal attention
    'cross_attention_dim': 512,
    'cross_attention_heads': 8,
    'cross_attention_dropout': 0.1,
    'projection_dropout': 0.1,
    # classifier (512 / 256 for both tasks, as before)
    'n_dense1_units': 512,
    'n_dense2_units': 256,
    'classifier_dropout': 0.3,
    'n_classes': 1,
}
