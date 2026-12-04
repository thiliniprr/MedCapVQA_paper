"""
Phase 1: Encode ROCOv2 images from LOCAL HuggingFace cache.

The dataset is already downloaded. We load from cache,
encode images using MedGemma's vision encoder, and save
compact embeddings to disk.

Usage:
    python encode_images.py
    python encode_images.py --split train
    python encode_images.py --cache_dir /path/to/your/hf_cache
    python encode_images.py --max_samples 100 --split train
    python encode_images.py --resume
    python encode_images.py --batch_size 4
"""

import torch
import numpy as np
import json
import os
import gc
import time
import argparse
from pathlib import Path
from PIL import Image
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor, BitsAndBytesConfig
from config import encode_config


# ════════════════════════════════════════════════════════════
# Argument parsing
# ════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="Encode ROCOv2 images from local HF cache"
    )
    parser.add_argument(
        '--cache_dir', type=str, default=None,
        help='HuggingFace cache directory where ROCOv2 is downloaded. '
             'Default: uses HF default cache (~/.cache/huggingface/datasets)'
    )
    parser.add_argument(
        '--split', type=str, default='all',
        choices=['all', 'train', 'validation', 'test'],
        help='Which split to encode (default: all)'
    )
    parser.add_argument(
        '--batch_size', type=int, default=None,
        help='Override encoding batch size'
    )
    parser.add_argument(
        '--max_samples', type=int, default=None,
        help='Limit samples per split (for testing)'
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Resume encoding from last saved chunk'
    )
    return parser.parse_args()


# ════════════════════════════════════════════════════════════
# Model loading
# ════════════════════════════════════════════════════════════

def load_vision_encoder(config):
    """
    Load MedGemma in 4-bit quantization for feature extraction.
    Model is frozen — no gradients needed.
    """
    model_name = config['model_name']
    device = config.get('device', 'cuda:0')

    print(f"\nLoading vision encoder: {model_name}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModel.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        attn_implementation="eager",
    )

    processor = AutoProcessor.from_pretrained(
        model_name, trust_remote_code=True
    )

    # Freeze everything — extraction only
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # Print model components
    print("\n  Model components:")
    for name, module in model.named_children():
        param_count = sum(p.numel() for p in module.parameters())
        print(f"    {name}: {param_count:,} params")

    if torch.cuda.is_available():
        mem = torch.cuda.memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n  GPU memory after loading: {mem:.2f} / {total:.1f} GB")

    return model, processor


# ════════════════════════════════════════════════════════════
# Embedding extraction
# ════════════════════════════════════════════════════════════

def estimate_num_image_tokens(inputs, model):
    """Estimate the number of image tokens in the sequence."""
    if hasattr(model, 'config') and hasattr(model.config, 'vision_config'):
        vis_cfg = model.config.vision_config
        image_size = getattr(vis_cfg, 'image_size', 224)
        patch_size = getattr(vis_cfg, 'patch_size', 14)
        num_patches = (image_size // patch_size) ** 2
        return num_patches + 1  # +1 for CLS token

    if 'pixel_values' in inputs:
        pv = inputs['pixel_values']
        if len(pv.shape) == 4:
            h, w = pv.shape[2], pv.shape[3]
            patch_size = 14
            return (h // patch_size) * (w // patch_size) + 1

    return 257  # Default: 256 patches + 1 CLS


@torch.no_grad()
def extract_single_embedding(model, processor, image, device='cuda:0'):
    """
    Extract vision embedding for a SINGLE image.
    This always works regardless of processor batch handling.
    
    Args:
        model     : MedGemma model (frozen)
        processor : MedGemma processor
        image     : Single PIL Image
        device    : GPU device
    
    Returns:
        dict with 'pooled' (hidden_dim,) and 'sequence' (n_tokens, hidden_dim)
    """
    prompt = "Describe this medical image in detail."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # Single image, single text — always consistent
    inputs = processor(
        text=text,
        images=[image],
        return_tensors="pt",
    )

    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }

    outputs = model(
        **inputs,
        output_hidden_states=True,
        return_dict=True,
    )

    hidden = outputs.hidden_states[-1]  # (1, seq_len, hidden_dim)
    num_img_tokens = estimate_num_image_tokens(inputs, model)

    img_hidden = hidden[:, :num_img_tokens, :]  # (1, n_img_tokens, hidden_dim)
    pooled = img_hidden.mean(dim=1)              # (1, hidden_dim)

    # Clean up to free GPU memory
    del inputs, outputs, hidden

    return {
        'pooled': pooled.squeeze(0).cpu(),          # (hidden_dim,)
        'sequence': img_hidden.squeeze(0).cpu(),     # (n_img_tokens, hidden_dim)
    }


@torch.no_grad()
def extract_batch_embeddings(model, processor, images, device='cuda:0'):
    """
    Extract vision embeddings for a batch of images.
    
    Strategy:
        1. Try true batch processing (fast) with list-of-lists format
        2. If that fails, fall back to processing one image at a time (reliable)
    
    Args:
        model     : MedGemma model (frozen)
        processor : MedGemma processor
        images    : List of PIL Images
        device    : GPU device
    
    Returns:
        embeddings : dict with 'pooled' and 'sequence' tensors
        successful_indices : list of indices that were successfully encoded
    """

    # ════════════════════════════════════════════════
    # Attempt 1: True batch processing (fast)
    # ════════════════════════════════════════════════
    try:
        prompt = "Describe this medical image in detail."

        messages_list = []
        for img in images:
            messages_list.append([
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt}
                    ]
                }
            ])

        texts = [
            processor.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True
            )
            for m in messages_list
        ]

        # KEY FIX: Pass images as list-of-lists
        # Each text corresponds to exactly one image
        # processor expects [[img1], [img2], ...] not [img1, img2, ...]
        inputs = processor(
            text=texts,
            images=[[img] for img in images],
            return_tensors="pt",
            padding=True,
        )

        inputs = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        outputs = model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        hidden = outputs.hidden_states[-1]
        num_img_tokens = estimate_num_image_tokens(inputs, model)

        img_hidden = hidden[:, :num_img_tokens, :]
        pooled = img_hidden.mean(dim=1)

        # Clean up
        del inputs, outputs, hidden

        return {
            'pooled': pooled.cpu(),
            'sequence': img_hidden.cpu(),
        }, list(range(len(images)))

    except Exception as batch_error:
        # ════════════════════════════════════════════════
        # Attempt 2: Process one at a time (reliable)
        # ════════════════════════════════════════════════
        error_msg = str(batch_error).lower()

        if any(keyword in error_msg for keyword in
               ['inconsistent', 'batch', 'size', 'mismatch']):
            print(f"    Batch processing failed (size mismatch). "
                  f"Using single-image mode...")
        else:
            print(f"    Batch error: {batch_error}")
            print(f"    Falling back to single-image mode...")

        torch.cuda.empty_cache()

        all_pooled = []
        all_sequence = []
        successful_indices = []

        for i, img in enumerate(images):
            try:
                emb = extract_single_embedding(
                    model, processor, img, device
                )
                all_pooled.append(emb['pooled'].unsqueeze(0))
                all_sequence.append(emb['sequence'].unsqueeze(0))
                successful_indices.append(i)

            except torch.cuda.OutOfMemoryError:
                print(f"    ⚠ OOM on image {i}. Clearing cache...")
                torch.cuda.empty_cache()
                continue

            except Exception as e:
                print(f"    ⚠ Image {i} failed: {e}")
                torch.cuda.empty_cache()
                continue

        if not all_pooled:
            return None, []

        return {
            'pooled': torch.cat(all_pooled, dim=0),
            'sequence': torch.cat(all_sequence, dim=0),
        }, successful_indices


# ════════════════════════════════════════════════════════════
# Chunk I/O
# ════════════════════════════════════════════════════════════

def save_chunk(out_dir, chunk_idx, pooled_list, seq_list,
               captions, image_ids, dtype):
    """Save a chunk of embeddings to disk."""
    chunk_path = out_dir / f"chunk_{chunk_idx:04d}.pt"

    pooled_tensor = torch.cat(pooled_list, dim=0).to(dtype)
    seq_tensor = torch.cat(seq_list, dim=0).to(dtype)

    chunk_data = {
        'embeddings_pooled': pooled_tensor,
        'embeddings_sequence': seq_tensor,
        'captions': captions,
        'image_ids': image_ids,
    }

    torch.save(chunk_data, chunk_path)

    size_mb = chunk_path.stat().st_size / (1024 ** 2)
    print(f"    ✓ Saved chunk {chunk_idx:04d}: "
          f"{len(captions)} samples, {size_mb:.1f} MB "
          f"(pooled: {pooled_tensor.shape}, seq: {seq_tensor.shape})")

    return size_mb


def get_resume_info(out_dir):
    """
    Check existing chunks to determine where to resume from.
    
    Returns:
        next_chunk_idx   : Index for the next chunk to save
        total_encoded    : Number of samples already encoded
        existing_ids     : Set of image_ids already encoded
    """
    chunk_files = sorted(out_dir.glob('chunk_*.pt'))

    if not chunk_files:
        return 0, 0, set()

    total_encoded = 0
    existing_ids = set()

    for chunk_file in chunk_files:
        try:
            chunk = torch.load(chunk_file, weights_only=False)
            total_encoded += len(chunk['captions'])
            existing_ids.update(chunk['image_ids'])
        except Exception as e:
            print(f"    ⚠ Could not read {chunk_file}: {e}")
            continue

    next_chunk_idx = len(chunk_files)

    print(f"  Resume info:")
    print(f"    Existing chunks  : {len(chunk_files)}")
    print(f"    Samples encoded  : {total_encoded:,}")
    print(f"    Unique image IDs : {len(existing_ids):,}")

    return next_chunk_idx, total_encoded, existing_ids


# ════════════════════════════════════════════════════════════
# GPU memory utilities
# ════════════════════════════════════════════════════════════

def clear_gpu_memory():
    """Aggressively clear GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_gpu_memory_str():
    """Get GPU memory usage string."""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        return f"{alloc:.1f}GB alloc / {reserved:.1f}GB reserved"
    return "N/A"


# ════════════════════════════════════════════════════════════
# Main encoding function
# ════════════════════════════════════════════════════════════

def encode_split(model, processor, config, split_name,
                 cache_dir=None, max_samples=None,
                 batch_size_override=None, resume=False):
    """
    Encode a dataset split from LOCAL HuggingFace cache.
    
    Args:
        model              : MedGemma model (frozen)
        processor          : MedGemma processor
        config             : encode_config dictionary
        split_name         : 'train', 'validation', or 'test'
        cache_dir          : Custom HF cache directory
        max_samples        : Override max samples limit
        batch_size_override: Override batch size
        resume             : Resume from last saved chunk
    
    Returns:
        metadata dict with encoding statistics
    """
    device = config.get('device', 'cuda:0')
    batch_size = batch_size_override or config.get('encoding_batch_size', 8)
    chunk_size = config.get('chunk_size', 5000)
    image_size = config.get('image_size', 224)

    # Max samples from config or argument
    if max_samples is None:
        max_samples = config.get('max_samples_per_split', {}).get(
            split_name, None
        )

    # Dtype for saving
    save_dtype = (torch.float16
                  if config.get('encoding_dtype', 'float16') == 'float16'
                  else torch.float32)

    # Output directory
    out_dir = Path(config['embeddings_dir']) / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"ENCODING SPLIT: {split_name}")
    print(f"{'=' * 60}")
    print(f"  Batch size   : {batch_size}")
    print(f"  Chunk size   : {chunk_size}")
    print(f"  Image size   : {image_size}×{image_size}")
    print(f"  Save dtype   : {save_dtype}")
    print(f"  Output dir   : {out_dir}")

    # ════════════════════════════════════════════════
    # Load dataset from LOCAL cache (NOT streaming)
    # ════════════════════════════════════════════════
    print(f"\n  Loading '{split_name}' from local cache...")

    load_kwargs = {
        'path': config['dataset_name'],
        'split': split_name,
        'trust_remote_code': True,
    }
    if cache_dir:
        load_kwargs['cache_dir'] = cache_dir
        print(f"  Cache dir: {cache_dir}")

    dataset = load_dataset(**load_kwargs)

    print(f"  ✓ Loaded: {len(dataset):,} samples")
    print(f"  Columns : {dataset.column_names}")

    # ── Identify columns ──
    image_col = config.get('image_column', 'image')
    caption_col = config.get('caption_column', 'caption')
    id_col = config.get('image_id_column', 'image_id')

    # Verify required columns exist
    for col_name, col_key in [(image_col, 'image'), (caption_col, 'caption')]:
        if col_name not in dataset.column_names:
            print(f"  ✗ Required column '{col_name}' not found!")
            print(f"    Available columns: {dataset.column_names}")
            print(f"    Update encode_config['{col_key}_column']")
            return None

    # ── Determine total samples to encode ──
    total_samples = len(dataset)
    if max_samples and max_samples < total_samples:
        total_samples = max_samples
        print(f"  Limiting to {total_samples:,} samples")

    # ── Resume support ──
    start_chunk_idx = 0
    start_sample_idx = 0
    existing_ids = set()

    if resume:
        start_chunk_idx, start_sample_idx, existing_ids = \
            get_resume_info(out_dir)

        if start_sample_idx >= total_samples:
            print(f"  ✓ Already fully encoded ({start_sample_idx:,} samples). "
                  f"Skipping.")
            return _build_metadata(
                out_dir, config, split_name, dataset,
                start_sample_idx, 0, start_chunk_idx, 0
            )

        print(f"  Resuming from sample {start_sample_idx:,}")

    # ════════════════════════════════════════════════
    # Encoding loop
    # ════════════════════════════════════════════════

    # Chunk accumulators
    chunk_embeddings_pooled = []
    chunk_embeddings_seq = []
    chunk_captions = []
    chunk_image_ids = []

    # Batch accumulators
    batch_images = []
    batch_captions = []
    batch_image_ids = []

    # Counters
    chunk_idx = start_chunk_idx
    total_encoded = start_sample_idx
    total_skipped = 0
    batch_fallback_count = 0

    start_time = time.time()
    last_log_time = start_time

    print(f"\n  Starting encoding from sample {start_sample_idx:,}...")
    print(f"  GPU memory: {get_gpu_memory_str()}")

    for sample_idx in range(start_sample_idx, total_samples):
        try:
            # ── Load sample from cache (random access) ──
            sample = dataset[sample_idx]

            # Get image
            image = sample.get(image_col)
            if image is None or not isinstance(image, Image.Image):
                total_skipped += 1
                continue

            # Get caption
            caption = str(sample.get(caption_col, '')).strip()
            if not caption:
                total_skipped += 1
                continue

            # Get image ID
            if id_col in sample and sample[id_col] is not None:
                image_id = str(sample[id_col]).strip()
            else:
                image_id = f"img_{sample_idx:06d}"

            # Skip if already encoded (resume mode)
            if resume and image_id in existing_ids:
                continue

            # ── Resize image ──
            image = image.convert('RGB').resize(
                (image_size, image_size), Image.LANCZOS
            )

            # Add to batch
            batch_images.append(image)
            batch_captions.append(caption)
            batch_image_ids.append(image_id)

            # ── Process batch when full ──
            if len(batch_images) >= batch_size:

                embeddings, successful_indices = extract_batch_embeddings(
                    model, processor, batch_images, device
                )

                if embeddings is None:
                    # All images in batch failed
                    total_skipped += len(batch_images)
                    print(f"    ⚠ Entire batch failed at sample "
                          f"{sample_idx}")
                else:
                    # Track if we fell back to single mode
                    if len(successful_indices) < len(batch_images):
                        batch_fallback_count += 1

                    chunk_embeddings_pooled.append(
                        embeddings['pooled'].to(save_dtype)
                    )
                    chunk_embeddings_seq.append(
                        embeddings['sequence'].to(save_dtype)
                    )

                    # Only add successfully encoded samples
                    for idx in successful_indices:
                        chunk_captions.append(batch_captions[idx])
                        chunk_image_ids.append(batch_image_ids[idx])

                    num_success = len(successful_indices)
                    num_failed = len(batch_images) - num_success
                    total_encoded += num_success
                    total_skipped += num_failed

                # Clear batch
                batch_images = []
                batch_captions = []
                batch_image_ids = []

                # Free image memory
                gc.collect()

                # ── Save chunk if full ──
                if len(chunk_captions) >= chunk_size:
                    save_chunk(
                        out_dir, chunk_idx,
                        chunk_embeddings_pooled,
                        chunk_embeddings_seq,
                        chunk_captions,
                        chunk_image_ids,
                        save_dtype
                    )

                    # Reset chunk accumulators
                    chunk_embeddings_pooled = []
                    chunk_embeddings_seq = []
                    chunk_captions = []
                    chunk_image_ids = []
                    chunk_idx += 1

                    # Clean up
                    gc.collect()
                    clear_gpu_memory()

                # ── Progress logging (every 30 seconds or 500 samples) ──
                current_time = time.time()
                time_since_log = current_time - last_log_time
                should_log = (
                    time_since_log >= 30 or
                    (total_encoded > 0 and total_encoded % 500 == 0)
                )

                if should_log and total_encoded > start_sample_idx:
                    elapsed = (current_time - start_time) / 60
                    encoded_this_run = total_encoded - start_sample_idx
                    rate = encoded_this_run / max(elapsed, 0.01)
                    remaining_samples = total_samples - total_encoded
                    eta = remaining_samples / max(rate, 1)
                    pct = total_encoded / total_samples * 100

                    print(
                        f"  [{pct:5.1f}%] "
                        f"Encoded: {total_encoded:>7,}/{total_samples:,} | "
                        f"Skipped: {total_skipped:>5} | "
                        f"Rate: {rate:.0f} img/min | "
                        f"ETA: {eta:.1f} min | "
                        f"GPU: {get_gpu_memory_str()} | "
                        f"Chunk buf: {len(chunk_captions)}"
                    )
                    last_log_time = current_time

        except torch.cuda.OutOfMemoryError:
            print(f"  ⚠ OOM at sample {sample_idx}. Clearing cache...")
            batch_images = []
            batch_captions = []
            batch_image_ids = []
            clear_gpu_memory()
            total_skipped += 1
            continue

        except Exception as e:
            total_skipped += 1
            if total_skipped % 100 == 0:
                print(f"  ⚠ {total_skipped} skipped so far "
                      f"(latest: sample {sample_idx}, error: {e})")
            continue

    # ════════════════════════════════════════════════
    # Process remaining batch
    # ════════════════════════════════════════════════
    if batch_images:
        print(f"\n  Processing final batch ({len(batch_images)} images)...")
        try:
            embeddings, successful_indices = extract_batch_embeddings(
                model, processor, batch_images, device
            )

            if embeddings is not None:
                chunk_embeddings_pooled.append(
                    embeddings['pooled'].to(save_dtype)
                )
                chunk_embeddings_seq.append(
                    embeddings['sequence'].to(save_dtype)
                )
                for idx in successful_indices:
                    chunk_captions.append(batch_captions[idx])
                    chunk_image_ids.append(batch_image_ids[idx])

                total_encoded += len(successful_indices)
                total_skipped += len(batch_images) - len(successful_indices)
            else:
                total_skipped += len(batch_images)

        except Exception as e:
            print(f"  ⚠ Final batch failed: {e}")
            total_skipped += len(batch_images)

    # ════════════════════════════════════════════════
    # Save remaining chunk
    # ════════════════════════════════════════════════
    if chunk_captions:
        save_chunk(
            out_dir, chunk_idx,
            chunk_embeddings_pooled,
            chunk_embeddings_seq,
            chunk_captions,
            chunk_image_ids,
            save_dtype
        )
        chunk_idx += 1

    # ════════════════════════════════════════════════
    # Save metadata
    # ════════════════════════════════════════════════
    elapsed = (time.time() - start_time) / 60

    metadata = _build_metadata(
        out_dir, config, split_name, dataset,
        total_encoded, total_skipped, chunk_idx, elapsed
    )

    # Add extra stats
    metadata['batch_fallback_count'] = batch_fallback_count

    with open(out_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # ════════════════════════════════════════════════
    # Print summary
    # ════════════════════════════════════════════════
    total_size_mb = sum(
        f.stat().st_size for f in out_dir.glob('chunk_*.pt')
    ) / (1024 ** 2)

    print(f"\n  {'─' * 50}")
    print(f"  Split '{split_name}' COMPLETE:")
    print(f"  {'─' * 50}")
    print(f"    Dataset size      : {len(dataset):,} samples")
    print(f"    Encoded           : {total_encoded:,} samples")
    print(f"    Skipped           : {total_skipped:,} samples")
    print(f"    Chunks saved      : {chunk_idx}")
    print(f"    Pooled dim        : {metadata.get('pooled_dim', 'N/A')}")
    print(f"    Sequence shape    : {metadata.get('sequence_shape', 'N/A')}")
    print(f"    Total storage     : {total_size_mb:.1f} MB")
    print(f"    Time              : {elapsed:.1f} min")
    print(f"    Batch fallbacks   : {batch_fallback_count}")
    if total_encoded > 0:
        print(f"    Per-sample storage: "
              f"{total_size_mb * 1024 / total_encoded:.1f} KB")
        rate = total_encoded / max(elapsed, 0.01)
        print(f"    Encoding rate     : {rate:.0f} images/min")
    print(f"  {'─' * 50}")

    return metadata


def _build_metadata(out_dir, config, split_name, dataset,
                    total_encoded, total_skipped, num_chunks, elapsed):
    """Build metadata dictionary."""
    # Get embedding dims from first chunk
    first_chunk_path = out_dir / "chunk_0000.pt"
    pooled_dim = 0
    seq_shape = []

    if first_chunk_path.exists():
        try:
            first_chunk = torch.load(first_chunk_path, weights_only=True)
            pooled_dim = first_chunk['embeddings_pooled'].shape[-1]
            seq_shape = list(first_chunk['embeddings_sequence'].shape[1:])
        except Exception:
            pass

    return {
        'split': split_name,
        'dataset_name': config['dataset_name'],
        'original_dataset_size': len(dataset),
        'total_samples': total_encoded,
        'total_skipped': total_skipped,
        'num_chunks': num_chunks,
        'chunk_size': config.get('chunk_size', 5000),
        'pooled_dim': pooled_dim,
        'sequence_shape': seq_shape,
        'dtype': config.get('encoding_dtype', 'float16'),
        'model_name': config['model_name'],
        'image_size': config.get('image_size', 224),
        'encoding_time_min': round(elapsed, 2),
        'source': 'local_cache',
    }


# ════════════════════════════════════════════════════════════
# Verification utility
# ════════════════════════════════════════════════════════════

def verify_encodings(embeddings_dir):
    """Verify all encoded splits."""
    embeddings_dir = Path(embeddings_dir)

    print(f"\n{'=' * 60}")
    print("VERIFYING ENCODINGS")
    print(f"{'=' * 60}")

    for split_dir in sorted(embeddings_dir.iterdir()):
        if not split_dir.is_dir():
            continue

        split_name = split_dir.name
        meta_path = split_dir / 'metadata.json'

        if not meta_path.exists():
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        # Load and verify first chunk
        chunk_path = split_dir / 'chunk_0000.pt'
        if not chunk_path.exists():
            print(f"  {split_name}: ⚠ No chunk files found")
            continue

        chunk = torch.load(chunk_path, weights_only=False)
        pooled = chunk['embeddings_pooled']

        has_nan = torch.isnan(pooled).any().item()
        has_inf = torch.isinf(pooled).any().item()

        total_mb = sum(
            f.stat().st_size for f in split_dir.glob('chunk_*.pt')
        ) / (1024 ** 2)

        status = '✓' if not has_nan and not has_inf else '⚠'

        print(f"\n  {status} {split_name}:")
        print(f"    Samples       : {meta['total_samples']:,}")
        print(f"    Chunks        : {meta['num_chunks']}")
        print(f"    Pooled dim    : {meta['pooled_dim']}")
        print(f"    Seq shape     : {meta['sequence_shape']}")
        print(f"    Storage       : {total_mb:.1f} MB")
        print(f"    Has NaN       : {has_nan}")
        print(f"    Has Inf       : {has_inf}")
        print(f"    Value range   : [{pooled.min():.4f}, {pooled.max():.4f}]")
        print(f"    Sample caption: {chunk['captions'][0][:80]}...")

    print(f"\n{'=' * 60}")


# ════════════════════════════════════════════════════════════
# Main entry point
# ════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    print("=" * 60)
    print("PHASE 1: ENCODING ROCOV2 FROM LOCAL CACHE")
    print("=" * 60)
    print(f"  Dataset      : {encode_config['dataset_name']}")
    print(f"  Cache dir    : {args.cache_dir or 'HF default'}")
    print(f"  Output dir   : {encode_config['embeddings_dir']}")
    print(f"  Split        : {args.split}")
    print(f"  Batch size   : {args.batch_size or encode_config.get('encoding_batch_size', 8)}")
    print(f"  Max samples  : {args.max_samples or 'all'}")
    print(f"  Resume       : {args.resume}")

    # ── Verify cache exists ──
    if args.cache_dir and not os.path.exists(args.cache_dir):
        print(f"\n  ✗ Cache directory not found: {args.cache_dir}")
        print(f"    Run: python download_rocov2.py --cache_dir {args.cache_dir}")
        return

    # ── Quick verification ──
    try:
        load_kwargs = {
            'path': encode_config['dataset_name'],
            'trust_remote_code': True,
        }
        if args.cache_dir:
            load_kwargs['cache_dir'] = args.cache_dir

        test_ds = load_dataset(**load_kwargs, split='train[:1]')
        print(f"\n  ✓ Dataset found in cache")
        print(f"    Columns: {test_ds.column_names}")
        print(f"    Sample : {test_ds[0].get('caption', 'N/A')[:80]}...")
        del test_ds
    except Exception as e:
        print(f"\n  ✗ Could not load dataset: {e}")
        print(f"    Run: python download_rocov2.py")
        return

    # ── Load vision encoder once ──
    model, processor = load_vision_encoder(encode_config)

    # ── Determine splits ──
    if args.split == 'all':
        splits = encode_config.get('splits', ['train', 'validation', 'test'])
    else:
        splits = [args.split]

    # ── Encode each split ──
    all_metadata = {}

    for split_name in splits:
        try:
            metadata = encode_split(
                model=model,
                processor=processor,
                config=encode_config,
                split_name=split_name,
                cache_dir=args.cache_dir,
                max_samples=args.max_samples,
                batch_size_override=args.batch_size,
                resume=args.resume,
            )

            if metadata:
                all_metadata[split_name] = metadata

        except Exception as e:
            print(f"\n  ✗ Failed to encode '{split_name}': {e}")
            import traceback
            traceback.print_exc()
            continue

    # ── Save global metadata ──
    if all_metadata:
        global_path = Path(encode_config['embeddings_dir']) / 'global_metadata.json'
        with open(global_path, 'w') as f:
            json.dump(all_metadata, f, indent=2)

    # ── Final summary ──
    print(f"\n{'=' * 60}")
    print("ENCODING COMPLETE — FINAL SUMMARY")
    print(f"{'=' * 60}")

    total_storage = 0
    total_samples = 0

    for split_name, meta in all_metadata.items():
        split_dir = Path(encode_config['embeddings_dir']) / split_name
        size_mb = sum(
            f.stat().st_size for f in split_dir.glob('chunk_*.pt')
        ) / (1024 ** 2)
        total_storage += size_mb
        total_samples += meta['total_samples']

        print(f"  {split_name:12s}: {meta['total_samples']:>7,} samples | "
              f"{size_mb:>8.1f} MB | {meta['encoding_time_min']:.1f} min")

    print(f"  {'─' * 50}")
    print(f"  {'TOTAL':12s}: {total_samples:>7,} samples | "
          f"{total_storage:>8.1f} MB")

    print(f"\n  Embeddings saved to: {encode_config['embeddings_dir']}")
    print(f"  Next step: python train.py")

    # ── Verify ──
    verify_encodings(encode_config['embeddings_dir'])

    # ── Clean up ──
    del model, processor
    gc.collect()
    clear_gpu_memory()

    print("\nDone!")


if __name__ == '__main__':
    main()