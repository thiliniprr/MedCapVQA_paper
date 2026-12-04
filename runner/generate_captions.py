#!/usr/bin/env python3
"""
Caption every VQA-Med 2019 image with the fine-tuned MedGemma captioner (Stage 1 of
MedCapVQA) and write the captions file (columns Image_ID, Caption). Model F (MedCapVQA) reads these
captions combined with structured fields (generate_structured_captions.py).

The captioner is the ROCOv2 model trained in ModelF_MedCapVQA/Medgemma_ROCOV2 (or the shared
pretrained captioner, given with --checkpoint):
  <medgemma-dir>/outputs_medgemma_finetuned/best_model_all/
      lm_adapter/        QLoRA adapter of google/medgemma-4b-it (r=16, all projections)
      projector.pt       EmbeddingProjector (2560 -> 8 virtual tokens)
      model_config.json

Stage A, image embeddings: exactly as data_generator.build_cache() made the training
cache -- MedGemma in 4-bit (bf16 compute on compute capability >= 8), the chat prompt
"Describe this medical image in detail.", vision tower -> multi_modal_projector ->
mean over tokens (2560-d). The embeddings are kept in <out>.embeddings.pt.
Stage B, captions: MedGemmaCaptionGenerator from model.py with the trained adapter and
projector, generation settings from the MedGemma config.py (3 beams, 80 new tokens,
no_repeat_ngram_size 3, repetition_penalty 1.2).

Both stages resume: images already in the embeddings file / captions CSV are skipped.

Usage
  python generate_captions.py                                 # all images
  python generate_captions.py --limit 16 --out smoke_captions.csv   # smoke test
"""
import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.environ.get('MEDCAP_DATASET', os.path.join(REPO_ROOT, 'dataset'))
MEDGEMMA_DIR = os.environ.get('MEDGEMMA_DIR', os.path.join(REPO_ROOT, 'ModelF_MedCapVQA', 'Medgemma_ROCOV2'))
IMAGE_EXTS = ['', '.jpg', '.jpeg', '.png']
PROMPT = 'Describe this medical image in detail.'   # data_generator.build_cache()


def list_images(image_dir, limit=None):
    names = sorted(n for n in os.listdir(image_dir) if not n.startswith('.'))
    ids = sorted({os.path.splitext(n)[0] for n in names})
    return ids[:limit] if limit else ids


def find_image(image_dir, image_id):
    for ext in IMAGE_EXTS:
        p = os.path.join(image_dir, image_id + ext)
        if os.path.isfile(p):
            return p
    return None


# ---------------------------------------------------------------------------
# Stage A: embeddings (same steps as data_generator.build_cache)
# ---------------------------------------------------------------------------
def load_encoder(model_name, compute_dtype):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True)
    full = AutoModelForImageTextToText.from_pretrained(model_name, quantization_config=bnb,
                                                       device_map='auto', trust_remote_code=True)
    full.eval()
    vision_tower, mm_projector = None, None
    targets = [full] + ([full.model] if hasattr(full, 'model') else [])
    for t in targets:
        if vision_tower is None:
            for attr in ['vision_tower', 'vision_model', 'visual', 'encoder']:
                if hasattr(t, attr):
                    vision_tower = getattr(t, attr)
                    break
        if mm_projector is None:
            for attr in ['multi_modal_projector', 'mm_projector', 'visual_projection']:
                if hasattr(t, attr):
                    mm_projector = getattr(t, attr)
                    break
    if vision_tower is None or mm_projector is None:
        sys.exit('could not find the vision tower / multi-modal projector in {}'.format(model_name))
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return full, processor, vision_tower, mm_projector, text_prompt


def encode_images(args, ids, emb_path, compute_dtype):
    import torch
    from PIL import Image
    store = torch.load(emb_path, map_location='cpu') if os.path.exists(emb_path) else {}
    todo = [i for i in ids if i not in store]
    print('embeddings: {} cached, {} to encode'.format(len(store), len(todo)))
    if not todo:
        return store
    full, processor, vision_tower, mm_projector, text_prompt = load_encoder(args.base_model, compute_dtype)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    t0, missing = time.time(), 0
    for k in range(0, len(todo), args.encode_batch):
        chunk = todo[k:k + args.encode_batch]
        imgs, keep = [], []
        for i in chunk:
            p = find_image(args.image_dir, i)
            if p is None:
                missing += 1
                continue
            imgs.append(Image.open(p).convert('RGB'))
            keep.append(i)
        if not imgs:
            continue
        inputs = processor(text=[text_prompt] * len(imgs), images=[[im] for im in imgs],
                           return_tensors='pt', padding=True)
        pixel_values = inputs['pixel_values'].to(device)
        with torch.no_grad():
            vision_out = vision_tower(pixel_values)
            hidden = vision_out.last_hidden_state
            projected = mm_projector(hidden)
            pooled = projected.mean(dim=1) if projected.dim() == 3 else projected
        pooled = pooled.detach().cpu().float()
        for i, v in zip(keep, pooled):
            if torch.isnan(v).any():
                print('  NaN embedding for', i)
                continue
            store[i] = v.clone()
        if (k // args.encode_batch) % 100 == 0:
            print('  encoded {} / {} ({:.1f} min)'.format(k + len(chunk), len(todo), (time.time() - t0) / 60))
            torch.save(store, emb_path)
    torch.save(store, emb_path)
    print('embeddings: {} images in {:.1f} min{}'.format(
        len(store), (time.time() - t0) / 60, ', {} images not found'.format(missing) if missing else ''))
    del full, vision_tower, mm_projector
    gc.collect()
    torch.cuda.empty_cache()
    return store


def compare_with_training_cache(store):
    """Mean / std of the new embeddings next to the ROCOv2 training cache (same encoder)."""
    import torch
    chunk = Path('rocov2_processed_medgemma/train/chunk_0000.pt')
    if not chunk.exists() or not store:
        return
    ref = torch.load(chunk, map_location='cpu', weights_only=False)['embeddings_pooled'].float()
    new = torch.stack(list(store.values())).float()
    print('embedding check   mean     std      L2 norm')
    print('  ROCOv2 cache   {:+.4f}  {:.4f}  {:.2f}'.format(ref.mean(), ref.std(), ref.norm(dim=1).mean()))
    print('  VQA-Med images {:+.4f}  {:.4f}  {:.2f}'.format(new.mean(), new.std(), new.norm(dim=1).mean()))


# ---------------------------------------------------------------------------
# Stage B: captions
# ---------------------------------------------------------------------------
def load_captioner(checkpoint, model_config):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from model import MedGemmaCaptionGenerator
    ckpt = Path(checkpoint)
    with open(ckpt / 'model_config.json') as f:
        saved = json.load(f)
    model_config = dict(model_config)
    model_config['num_virtual_tokens'] = saved.get('num_virtual_tokens', 8)
    cap = MedGemmaCaptionGenerator(model_config, saved['vision_dim'])
    # MedGemmaCaptionGenerator already wraps the LM with a LoRA of the same shape, so the
    # trained adapter weights are loaded into it directly.
    sd = load_file(str(ckpt / 'lm_adapter' / 'adapter_model.safetensors'))
    res = set_peft_model_state_dict(cap.lm, sd)
    unexpected = list(getattr(res, 'unexpected_keys', []) or [])
    missing = [k for k in (getattr(res, 'missing_keys', []) or []) if 'lora_' in k]
    if unexpected or missing:
        sys.exit('adapter does not match the model: {} unexpected, {} missing LoRA keys (e.g. {})'.format(
            len(unexpected), len(missing), (unexpected + missing)[:3]))
    nonzero_b = sum(int(p.abs().sum() > 0) for n, p in cap.lm.named_parameters() if 'lora_B' in n)
    if nonzero_b == 0:
        sys.exit('adapter weights were not loaded (all lora_B are zero)')
    cap.projector.load_state_dict(torch.load(ckpt / 'projector.pt', map_location='cpu', weights_only=False))
    cap.eval()
    print('captioner: {} adapter tensors and the projector loaded from {}'.format(len(sd), ckpt))
    return cap


def write_captions(args, ids, store, model_config):
    import torch
    done = set()
    if os.path.exists(args.out) and not args.overwrite:
        with open(args.out, encoding='utf-8') as f:
            done = {r['Image_ID'] for r in csv.DictReader(f)}
    todo = [i for i in ids if i in store and i not in done]
    print('captions: {} done, {} to generate'.format(len(done), len(todo)))
    if not todo:
        return
    cap = load_captioner(args.checkpoint, model_config)
    new = not os.path.exists(args.out) or args.overwrite
    t0, empty = time.time(), 0
    with open(args.out, 'w' if new else 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['Image_ID', 'Caption'])
        for k in range(0, len(todo), args.gen_batch):
            chunk = todo[k:k + args.gen_batch]
            emb = torch.stack([store[i] for i in chunk])
            with torch.no_grad():
                caps = cap.generate(emb, max_new_tokens=model_config.get('max_new_tokens', 80))
            for i, c in zip(chunk, caps):
                c = ' '.join(c.split())
                empty += int(not c)
                w.writerow([i, c])
            f.flush()
            if (k // args.gen_batch) % 10 == 0:
                print('  {} / {} captions ({:.1f} min)  e.g. {}: {}'.format(
                    k + len(chunk), len(todo), (time.time() - t0) / 60, chunk[0], caps[0][:120]))
    print('captions: wrote {} in {:.1f} min ({} empty) -> {}'.format(
        len(todo), (time.time() - t0) / 60, empty, args.out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--medgemma-dir', default=MEDGEMMA_DIR, help='folder with the MedGemma captioner code')
    p.add_argument('--checkpoint', default=None,
                   help='default: <medgemma-dir>/outputs_medgemma_finetuned/best_model_all')
    p.add_argument('--image-dir', default=DATASET + '/Images')
    p.add_argument('--out', default=DATASET + '/medgemma_captions_new.csv')
    p.add_argument('--limit', type=int, default=None, help='first N images only (smoke test)')
    p.add_argument('--encode-batch', type=int, default=4, help='encoding_batch_size in the MedGemma config')
    p.add_argument('--gen-batch', type=int, default=16)
    p.add_argument('--overwrite', action='store_true', help='regenerate captions that already exist')
    args = p.parse_args()

    args.out = os.path.abspath(args.out)
    args.image_dir = os.path.abspath(args.image_dir)
    args.checkpoint = os.path.abspath(args.checkpoint or os.path.join(
        args.medgemma_dir, 'outputs_medgemma_finetuned', 'best_model_all'))
    if not os.path.isdir(args.checkpoint):
        sys.exit('checkpoint not found: {}'.format(args.checkpoint))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sys.path.insert(0, args.medgemma_dir)
    os.chdir(args.medgemma_dir)
    from config import data_config, model_config   # MedGemma folder config (prints a summary)
    import torch
    args.base_model = model_config['model_name']
    compute_dtype = torch.bfloat16 if data_config.get('encoding_dtype') == 'bfloat16' else torch.float32

    ids = list_images(args.image_dir, args.limit)
    print('{} images in {}'.format(len(ids), args.image_dir))
    emb_path = os.path.splitext(args.out)[0] + '.embeddings.pt'
    store = encode_images(args, ids, emb_path, compute_dtype)
    compare_with_training_cache(store)
    write_captions(args, ids, store, model_config)


if __name__ == '__main__':
    main()
