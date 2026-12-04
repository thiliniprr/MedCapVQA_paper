import os
import torch


def get_safe_dtype():
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        compute = capability[0] * 10 + capability[1]
        if compute >= 80:
            return 'bfloat16'
        else:
            return 'float32'
    return 'float32'


SAFE_COMPUTE_DTYPE = get_safe_dtype()


data_config = {
    # HuggingFace dataset (source)
    'dataset_name': 'eltorio/ROCOv2',
    'image_column': 'image',
    'caption_column': 'caption',
    'image_id_column': 'image_id',
    
    # Model used for encoding (must match training model)
    'model_name': 'google/medgemma-4b-it',

    # Cache directory
    'cache_dir': './rocov2_processed_medgemma',
    'chunk_size': 5000,

    # Caption settings
    'max_caption_length': 128,

    # Encoding settings
    'encoding_batch_size': 4,
    'encoding_dtype': SAFE_COMPUTE_DTYPE,

    # DataLoader
    'num_workers': 4,
    'prefetch_factor': 4,

    # Val limit
    'max_val_samples': 2000,

    'random_seed': 42,
}

model_config = {
    'model_name': 'google/medgemma-4b-it',
    'output_dir': './outputs_medgemma_finetuned',

    # QLoRA
    'use_qlora': True,
    'quantization_bits': 4,
    'bnb_4bit_compute_dtype': SAFE_COMPUTE_DTYPE,
    'bnb_4bit_quant_type': 'nf4',
    'bnb_4bit_use_double_quant': True,

    # LoRA
    'lora_r': 16,
    'lora_alpha': 32,
    'lora_dropout': 0.05,
    'lora_target_modules': [
        'q_proj', 'k_proj', 'v_proj', 'o_proj',
        'gate_proj', 'up_proj', 'down_proj',
    ],

    # Training
    'batch_size': 32,
    'gradient_accumulation_steps': 32,
    'num_epochs': 15,
    'learning_rate': 2e-4,
    'weight_decay': 0.01,
    'warmup_ratio': 0.03,
    'max_grad_norm': 1.0,

    # Memory
    'fp16': SAFE_COMPUTE_DTYPE != 'float32',
    'gradient_checkpointing': True,
    'optim': 'paged_adamw_8bit',

    # Generation
    'num_beams': 3,
    'max_new_tokens': 80,
    'no_repeat_ngram_size': 3,
    'repetition_penalty': 1.2,

    # Checkpointing
    'logging_steps': 50,
    'early_stopping_patience': 10,
}

for d in [data_config['cache_dir'], model_config['output_dir']]:
    os.makedirs(d, exist_ok=True)

print("=" * 60)
print("CONFIGURATION")
print("=" * 60)
print(f"  Model          : {model_config['model_name']}")
print(f"  Cache dir      : {data_config['cache_dir']}")
print(f"  Compute dtype  : {SAFE_COMPUTE_DTYPE}")
print(f"  FP16 training  : {model_config['fp16']}")
print(f"  Batch          : {model_config['batch_size']} "
      f"(eff: {model_config['batch_size'] * model_config['gradient_accumulation_steps']})")
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability()
    print(f"  GPU            : {torch.cuda.get_device_name(0)}")
    print(f"  Compute cap    : {cap[0]}.{cap[1]}")
print("=" * 60)