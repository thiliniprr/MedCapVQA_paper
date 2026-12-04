"""
Model F (VLM): frozen Qwen2-VL-2B reads the image and the question; its last hidden layer, mean-pooled
over the tokens, is cached once per data configuration, and a classifier (FastClassifier) is trained on
the cached vectors. MedCapVQA_V2 clean training cycle.

The runner (MedCapVQA_V2/runner) sets the split files, the class count and the shared training settings
(AdamW, learning rate 5e-5, warm-up + cosine, batch size 16, BCE for binary / cross-entropy with label
smoothing 0.1 for multiclass). This file holds the model's own architecture and inputs.
"""
import os

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = os.environ.get('MEDCAP_DATASET', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset'))   # shared features live here

data_config = {
    # set by the runner for each data configuration
    'train_metadata_path': None,
    'val_metadata_path': None,
    'test_metadata_path': None,
    'output_classes_file': None,                   # multiclass only
    'image_dir': os.environ.get('MEDCAP_DATASET', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dataset')) + '/Images',
}

model_config = {
    # vision-language model (frozen; used once to build the feature cache)
    'vlm_model_name': 'Qwen/Qwen2-VL-2B-Instruct',
    'max_length': 2048,
    'image_size': 224,
    'min_pixels': 56 * 56,
    'max_pixels': 224 * 224,
    'lora_r': 8,                                   # LoRA adapters are created but never trained
    'lora_alpha': 16,
    'lora_dropout': 0.1,
    'lora_target_modules': ['q_proj', 'v_proj'],
    'hidden_size': 1536,
    'feature_batch_size': 16,                      # feature extraction batch
    'num_workers': 4,
    # cached features (shared dataset folder): vlm_features_<configuration>_official/<split>/features.pt
    'feature_cache_pattern': DATASET + '/vlm_features_{task}_official',
    # V2: standardise every feature dimension with the mean / SD of the training split before the
    # classifier. The raw pooled hidden states have a few very large dimensions, which saturated the
    # sigmoid and left the binary classifier at chance (0.50) in the previous cycle.
    'standardize_features': True,
    # classifier: binary 512 / 256 units, multiclass 1024 / 1024 (set by the runner, as before)
    'n_dense1_units': 512,
    'n_dense2_units': 256,
    'n_classes': 1,
}
