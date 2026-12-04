"""
Dataset with automatic vision embedding cache.

First run:  Downloads ROCOv2 → encodes images → saves cache to disk
Later runs: Loads directly from cache (instant)

Cache structure:
    rocov2_processed_medgemma/
    ├── train/
    │   ├── metadata.json
    │   ├── chunk_0000.pt   (samples 0–4999)
    │   ├── chunk_0001.pt   (samples 5000–9999)
    │   └── ...
    └── validation/
        ├── metadata.json
        └── chunk_0000.pt
"""

import os
import json
import gc
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# ════════════════════════════════════════════════════════════
# Phase 1: Cache Builder
# ════════════════════════════════════════════════════════════

def is_cache_ready(cache_dir, split):
    """Check if cache exists and has metadata."""
    split_dir = Path(cache_dir) / split
    meta_path = split_dir / 'metadata.json'

    if not meta_path.exists():
        return False

    with open(meta_path, 'r') as f:
        meta = json.load(f)

    # Verify chunks exist
    expected_chunks = meta.get('num_chunks', 0)
    actual_chunks = len(list(split_dir.glob('chunk_*.pt')))

    if actual_chunks < expected_chunks:
        print(f"  ⚠ Cache incomplete: {actual_chunks}/{expected_chunks} chunks")
        return False

    return True


def build_cache(data_config, split='train'):
    """
    Encode images from HuggingFace and save as cached embeddings.

    Uses 4-bit quantized MedGemma to fit on V100 16GB.
    Only needs the vision tower + projector, but we load the full
    model quantized since extracting just the vision tower is tricky.
    """
    from datasets import load_dataset
    from transformers import (
        AutoProcessor,
        AutoModelForImageTextToText,
        BitsAndBytesConfig,
    )
    from PIL import Image

    cache_dir = Path(data_config['cache_dir']) / split
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"BUILDING CACHE: {split}")
    print(f"{'='*60}")

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # ── Determine safe compute dtype ──
    encode_dtype = data_config.get('encoding_dtype', 'float32')
    if encode_dtype == 'bfloat16':
        compute_dtype = torch.bfloat16
    else:
        compute_dtype = torch.float32
    print(f"  Compute dtype: {compute_dtype}")

    model_name = data_config.get('model_name', 'google/medgemma-4b-it')

    # ── Load processor ──
    print(f"  Loading processor: {model_name}")
    processor = AutoProcessor.from_pretrained(
        model_name, trust_remote_code=True
    )

    # ════════════════════════════════════════════════════════
    # Load model with 4-bit quantization to fit V100 16GB
    # Full model float32 = ~16GB (OOM)
    # 4-bit quantized = ~3-4GB (fits easily)
    # ════════════════════════════════════════════════════════
    print(f"  Loading model (4-bit quantized)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )

    full_model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    full_model.eval()

    mem = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"  GPU memory after loading: {mem:.1f} GB")

    # ── Find vision tower ──
    vision_tower = None
    mm_projector = None

    # Search in model and model.model
    search_targets = [full_model]
    if hasattr(full_model, 'model'):
        search_targets.append(full_model.model)

    for target in search_targets:
        if vision_tower is None:
            for attr in ['vision_tower', 'vision_model', 'visual',
                         'encoder']:
                if hasattr(target, attr):
                    vision_tower = getattr(target, attr)
                    print(f"  Vision tower: {type(target).__name__}.{attr}")
                    break

        if mm_projector is None:
            for attr in ['multi_modal_projector', 'mm_projector',
                         'visual_projection']:
                if hasattr(target, attr):
                    mm_projector = getattr(target, attr)
                    print(f"  MM projector: {type(target).__name__}.{attr}")
                    break

    if vision_tower is None:
        print(f"  ⚠ Could not find vision tower!")
        print(f"    Model type: {type(full_model).__name__}")
        print(f"    Attributes: {[a for a in dir(full_model) if not a.startswith('_')]}")
        if hasattr(full_model, 'model'):
            print(f"    model attrs: {[a for a in dir(full_model.model) if not a.startswith('_')]}")
        raise RuntimeError("Cannot find vision tower")

    # ──────────────────────────────────────────────────────────────
    # FIX 1: Build a chat-template prompt for the processor.
    #
    # MedGemma uses a Gemma3Processor that REQUIRES text input
    # alongside images. Calling processor(images=...) without text
    # returns None, which causes:
    #     'NoneType' object is not subscriptable
    # on every batch → 0 cached samples → torch.cat([]) crash.
    # ──────────────────────────────────────────────────────────────
    _prompt = "Describe this medical image in detail."
    _messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": _prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(
        _messages, tokenize=False, add_generation_prompt=True
    )
    print(f"  Processor prompt prepared ({len(text_prompt)} chars)")
    # ──────────────────────────────────────────────────────────────

    # ── Load HuggingFace dataset ──
    hf_split = 'validation' if split in ('val', 'validation') else split
    print(f"  Loading dataset: {data_config['dataset_name']} [{hf_split}]")

    dataset = load_dataset(
        data_config['dataset_name'],
        split=hf_split,
        trust_remote_code=True,
    )

    total_samples = len(dataset)
    chunk_size = data_config.get('chunk_size', 5000)
    batch_size = data_config.get('encoding_batch_size', 4)
    image_col = data_config.get('image_column', 'image')
    caption_col = data_config.get('caption_column', 'caption')
    id_col = data_config.get('image_id_column', 'image_id')

    print(f"  Total samples: {total_samples:,}")
    print(f"  Chunk size: {chunk_size}")
    print(f"  Batch size: {batch_size}")

    # ── Encode in batches, save in chunks ──
    all_pooled = []
    all_captions = []
    all_image_ids = []
    chunk_idx = 0
    nan_count = 0
    pooled_dim = None
    processed = 0

    for start_idx in range(0, total_samples, batch_size):
        end_idx = min(start_idx + batch_size, total_samples)
        batch_samples = dataset[start_idx:end_idx]

        # Get images
        images = batch_samples[image_col]

        # Convert to RGB PIL
        pil_images = []
        for img in images:
            try:
                if isinstance(img, Image.Image):
                    pil_images.append(img.convert('RGB'))
                else:
                    pil_images.append(img)
            except Exception:
                # Skip broken images
                pil_images.append(
                    Image.new('RGB', (224, 224), (128, 128, 128))
                )

        try:
            # ──────────────────────────────────────────────────
            # FIX 1 (continued): Pass text + images to processor
            #
            # - One text prompt per image in the batch
            # - images as list-of-lists so each text maps to one
            #   image (same pattern as encode_images.py)
            # ──────────────────────────────────────────────────
            texts = [text_prompt] * len(pil_images)
            inputs = processor(
                text=texts,
                images=[[img] for img in pil_images],
                return_tensors='pt',
                padding=True,
            )

            if inputs is None or 'pixel_values' not in inputs:
                print(f"  ⚠ Processor returned no pixel_values "
                      f"at batch {start_idx}, skipping")
                continue
            # ──────────────────────────────────────────────────

            pixel_values = inputs['pixel_values'].to(device)

            # Forward through vision tower
            with torch.no_grad():
                vision_out = vision_tower(pixel_values)

                # Get pooled representation
                if hasattr(vision_out, 'pooler_output') and \
                        vision_out.pooler_output is not None:
                    pooled = vision_out.pooler_output
                elif hasattr(vision_out, 'last_hidden_state'):
                    hidden = vision_out.last_hidden_state
                    pooled = hidden.mean(dim=1)
                elif isinstance(vision_out, tuple):
                    hidden = vision_out[0]
                    pooled = hidden.mean(dim=1) if hidden.dim() == 3 else hidden
                else:
                    pooled = vision_out.mean(dim=1) if vision_out.dim() == 3 else vision_out

                # Optionally pass through mm_projector
                if mm_projector is not None:
                    try:
                        if hasattr(vision_out, 'last_hidden_state'):
                            proj_input = vision_out.last_hidden_state
                        else:
                            proj_input = pooled.unsqueeze(1)

                        projected = mm_projector(proj_input)
                        pooled = (projected.mean(dim=1)
                                  if projected.dim() == 3
                                  else projected)
                    # ──────────────────────────────────────────
                    # FIX 2: Log projector failures instead of
                    # silently swallowing them with bare except.
                    # Only print once (first batch) to avoid spam.
                    # ──────────────────────────────────────────
                    except Exception as proj_err:
                        if start_idx == 0:
                            print(f"  ⚠ mm_projector failed: {proj_err}")
                            print(f"    Using unprojected vision "
                                  f"embeddings (dim={pooled.shape[-1]})")
                    # ──────────────────────────────────────────

            # Move to CPU as float32
            pooled = pooled.detach().cpu().float()

            if pooled_dim is None and pooled.shape[0] > 0:
                pooled_dim = pooled.shape[-1]

            # Check for NaN per sample
            nan_mask = torch.isnan(pooled).any(dim=-1)
            n_nan = nan_mask.sum().item()
            nan_count += n_nan

            # Get captions and IDs
            captions = batch_samples[caption_col]
            image_ids = batch_samples.get(
                id_col,
                [f"img_{start_idx+i}" for i in range(len(captions))]
            )
            if not isinstance(captions, list):
                captions = list(captions)
            if not isinstance(image_ids, list):
                image_ids = list(image_ids)

            # Collect valid samples only
            for i in range(pooled.shape[0]):
                if not nan_mask[i]:
                    all_pooled.append(pooled[i:i+1])
                    all_captions.append(captions[i])
                    all_image_ids.append(
                        str(image_ids[i]) if i < len(image_ids)
                        else f"img_{start_idx+i}"
                    )

            processed += (end_idx - start_idx)

        except torch.cuda.OutOfMemoryError:
            print(f"  ⚠ OOM at batch {start_idx}, clearing memory...")
            gc.collect()
            torch.cuda.empty_cache()
            continue

        except Exception as e:
            print(f"  ⚠ Error at batch {start_idx}: {e}")
            continue

        # ── Save chunk when full ──
        while len(all_captions) >= chunk_size:
            chunk_pooled = torch.cat(all_pooled[:chunk_size], dim=0)

            _save_chunk(
                cache_dir, chunk_idx,
                chunk_pooled,
                all_captions[:chunk_size],
                all_image_ids[:chunk_size],
            )

            # Verify saved chunk
            saved = torch.load(
                cache_dir / f'chunk_{chunk_idx:04d}.pt',
                weights_only=False
            )
            saved_nan = torch.isnan(
                saved['embeddings_pooled']
            ).any().item()

            print(f"    Saved chunk_{chunk_idx:04d}.pt: "
                  f"{chunk_size} samples, "
                  f"NaN: {saved_nan} "
                  f"[{processed}/{total_samples} encoded]")
            del saved

            all_pooled = all_pooled[chunk_size:]
            all_captions = all_captions[chunk_size:]
            all_image_ids = all_image_ids[chunk_size:]
            chunk_idx += 1

        # Progress
        if (start_idx // batch_size) % 100 == 0 and start_idx > 0:
            pct = 100 * processed / total_samples
            mem = (torch.cuda.memory_allocated() / 1e9
                   if torch.cuda.is_available() else 0)
            print(f"    Progress: {processed:,}/{total_samples:,} "
                  f"({pct:.1f}%) | NaN: {nan_count} | "
                  f"GPU: {mem:.1f}GB")

            # Periodic memory cleanup
            gc.collect()
            torch.cuda.empty_cache()

    # ── Save remaining samples ──
    if len(all_captions) > 0:
        chunk_pooled = torch.cat(all_pooled, dim=0)
        _save_chunk(
            cache_dir, chunk_idx,
            chunk_pooled,
            all_captions,
            all_image_ids,
        )
        print(f"    Saved chunk_{chunk_idx:04d}.pt: "
              f"{len(all_captions)} samples (final)")
        chunk_idx += 1

    # ── Save metadata ──
    total_cached = 0
    for f in sorted(cache_dir.glob('chunk_*.pt')):
        chunk = torch.load(f, weights_only=False)
        total_cached += len(chunk['captions'])
        del chunk

    metadata = {
        'total_samples': total_cached,
        'num_chunks': chunk_idx,
        'chunk_size': chunk_size,
        'pooled_dim': pooled_dim,
        'encoding_dtype': 'float32',
        'compute_dtype': str(compute_dtype),
        'model_name': model_name,
        'nan_skipped': nan_count,
        'source_dataset': data_config['dataset_name'],
        'split': split,
    }

    with open(cache_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n  ✓ Cache complete:")
    print(f"    Samples  : {total_cached:,}")
    print(f"    Chunks   : {chunk_idx}")
    print(f"    NaN skip : {nan_count}")
    print(f"    Pooled dim: {pooled_dim}")
    print(f"    Dir      : {cache_dir}")

    # ── Cleanup ──
    del full_model, vision_tower
    if mm_projector is not None:
        del mm_projector
    gc.collect()
    torch.cuda.empty_cache()

    mem = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"    GPU after cleanup: {mem:.1f} GB")


def _save_chunk(cache_dir, chunk_idx, pooled_list, captions, image_ids):
    """Save a chunk of embeddings to disk."""
    if isinstance(pooled_list, list):
        pooled_tensor = torch.cat(pooled_list, dim=0)
    else:
        pooled_tensor = pooled_list

    chunk = {
        'embeddings_pooled': pooled_tensor.float(),
        'captions': captions,
        'image_ids': image_ids,
    }

    path = cache_dir / f'chunk_{chunk_idx:04d}.pt'
    torch.save(chunk, path)


# ════════════════════════════════════════════════════════════
# Phase 2: Cached Dataset
# ════════════════════════════════════════════════════════════

class CachedCaptionDataset(Dataset):
    """
    Loads pre-encoded vision embeddings from cache.
    Supports sample range selection via start/end indices.
    """

    def __init__(self, data_config, model_config, mode='train',
                 start=None, end=None):
        """
        Args:
            start: First sample index (inclusive). None = 0
            end:   Last sample index (exclusive). None = all
        """
        super().__init__()
        self.mode = mode
        self.data_config = data_config

        # Resolve cache directory
        cache_dir = Path(data_config['cache_dir']) / mode
        if not cache_dir.exists() and mode == 'val':
            cache_dir = Path(data_config['cache_dir']) / 'validation'

        if not cache_dir.exists():
            raise FileNotFoundError(f"Cache not found: {cache_dir}")

        self.cache_dir = cache_dir

        # Load metadata
        meta_path = cache_dir / 'metadata.json'
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                self.metadata = json.load(f)
            print(f"[{mode}] Cache: {self.metadata['total_samples']:,} samples, "
                  f"dim={self.metadata.get('pooled_dim', '?')}")
        else:
            self.metadata = {}

        # ── Load all chunks ──
        chunk_files = sorted(cache_dir.glob('chunk_*.pt'))
        print(f"[{mode}] Loading {len(chunk_files)} chunks...")

        all_pooled = []
        all_captions = []
        all_image_ids = []

        for cf in chunk_files:
            chunk = torch.load(cf, weights_only=False)
            all_pooled.append(chunk['embeddings_pooled'])
            all_captions.extend(chunk['captions'])
            all_image_ids.extend(chunk['image_ids'])

            print(f"    {cf.name}: {len(chunk['captions']):,} samples")
            del chunk

        # ──────────────────────────────────────────────────────
        # FIX 3: Give a clear error when cache is empty instead
        # of crashing inside torch.cat with a cryptic message.
        # ──────────────────────────────────────────────────────
        if not all_pooled:
            raise RuntimeError(
                f"Cache at '{cache_dir}' contains 0 samples. "
                f"This usually means the cache build failed. "
                f"Delete the directory and re-run:\n"
                f"  rm -rf {cache_dir}"
            )
        # ──────────────────────────────────────────────────────

        self.embeddings_pooled = torch.cat(all_pooled, dim=0)
        self.captions = all_captions
        self.image_ids = all_image_ids
        total_available = len(self.captions)

        # ── Apply range selection (training only) ──
        if mode == 'train' and (start is not None or end is not None):
            s = start or 0
            e = end or total_available
            s = max(0, min(s, total_available))
            e = max(s, min(e, total_available))

            self.embeddings_pooled = self.embeddings_pooled[s:e]
            self.captions = self.captions[s:e]
            self.image_ids = self.image_ids[s:e]

            print(f"  [{mode}] Range: [{s:,}, {e:,}) → "
                  f"{len(self.captions):,} samples")
        else:
            # Apply max_val_samples limit for validation
            max_key = f'max_{mode}_samples'
            max_samples = data_config.get(max_key, None)
            if max_samples and len(self.captions) > max_samples:
                rng = np.random.RandomState(
                    data_config.get('random_seed', 42)
                )
                indices = sorted(
                    rng.choice(len(self.captions), max_samples, replace=False)
                )
                self.embeddings_pooled = self.embeddings_pooled[indices]
                self.captions = [self.captions[i] for i in indices]
                self.image_ids = [self.image_ids[i] for i in indices]
                print(f"  [{mode}] Limited to {max_samples} samples")

        # ── Validate embeddings ──
        nan_count = torch.isnan(self.embeddings_pooled).any(dim=-1).sum().item()
        if nan_count > 0:
            print(f"  ⚠ {nan_count} samples have NaN — filtering...")
            valid_mask = ~torch.isnan(self.embeddings_pooled).any(dim=-1)
            self.embeddings_pooled = self.embeddings_pooled[valid_mask]
            valid_idx = valid_mask.tolist()
            self.captions = [c for c, v in zip(self.captions, valid_idx) if v]
            self.image_ids = [c for c, v in zip(self.image_ids, valid_idx) if v]
            print(f"  After filtering: {len(self.captions):,} samples")

        # ── Tokenizer ──
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_config['model_name'],
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.max_caption_length = data_config.get('max_caption_length', 128)

        # ── Summary ──
        pooled_mb = (
            self.embeddings_pooled.nelement() *
            self.embeddings_pooled.element_size()
        ) / (1024 ** 2)
        avg_cap = np.mean([len(c.split()) for c in self.captions])

        print(f"\n  [{mode}] Dataset ready:")
        print(f"    Samples      : {len(self.captions):,}")
        print(f"    Pooled shape : {self.embeddings_pooled.shape}")
        print(f"    RAM          : {pooled_mb:.1f} MB")
        print(f"    Avg caption  : {avg_cap:.1f} words")

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        caption = self.captions[idx]
        pooled_emb = self.embeddings_pooled[idx]

        caption_enc = self.tokenizer(
            caption,
            max_length=self.max_caption_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )

        labels = caption_enc['input_ids'].squeeze(0).clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'vision_embedding_pooled': pooled_emb,
            'labels': labels,
            'attention_mask': caption_enc['attention_mask'].squeeze(0),
            'caption_text': caption,
        }

    def get_tokenizer(self):
        return self.tokenizer

    def get_embedding_dim(self):
        return self.embeddings_pooled.shape[-1]


# ════════════════════════════════════════════════════════════
# Collator and DataLoader
# ════════════════════════════════════════════════════════════

def collate_fn(batch):
    caption_texts = [item.pop('caption_text') for item in batch]
    collated = {
        key: torch.stack([item[key] for item in batch])
        for key in batch[0].keys()
    }
    collated['caption_text'] = caption_texts
    return collated


def create_data_loaders(data_config, model_config,
                        start=None, end=None):
    """
    Create data loaders. Builds cache automatically if needed.

    Args:
        start: First training sample index (inclusive)
        end:   Last training sample index (exclusive)
    """
    cache_dir = data_config['cache_dir']

    # ── Build cache if needed ──
    if not is_cache_ready(cache_dir, 'train'):
        print("\n  Cache not found — building from HuggingFace...")
        build_cache(data_config, split='train')
    else:
        meta_path = Path(cache_dir) / 'train' / 'metadata.json'
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"\n  ✓ Train cache ready: {meta['total_samples']:,} samples, "
              f"{meta['num_chunks']} chunks")

    val_split = 'validation'
    if not is_cache_ready(cache_dir, val_split):
        if is_cache_ready(cache_dir, 'val'):
            val_split = 'val'
        else:
            print("\n  Val cache not found — building...")
            build_cache(data_config, split='validation')

    # ── Create datasets ──
    train_dataset = CachedCaptionDataset(
        data_config, model_config, mode='train',
        start=start, end=end,
    )

    val_dataset = CachedCaptionDataset(
        data_config, model_config, mode=val_split,
    )

    # ── Create loaders ──
    train_loader = DataLoader(
        train_dataset,
        batch_size=model_config['batch_size'],
        shuffle=True,
        num_workers=data_config.get('num_workers', 4),
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=model_config['batch_size'],
        shuffle=False,
        num_workers=data_config.get('num_workers', 4),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )

    print(f"\n  Data loaders:")
    print(f"    Train: {len(train_loader)} batches "
          f"({len(train_dataset)} samples)")
    print(f"    Val  : {len(val_loader)} batches "
          f"({len(val_dataset)} samples)")

    return train_dataset, val_dataset, train_loader, val_loader