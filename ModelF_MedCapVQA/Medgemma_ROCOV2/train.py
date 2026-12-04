import torch
import numpy as np
import os
import csv
import random
import gc
import time
from pathlib import Path

from config import data_config, model_config
from model import MedGemmaCaptionGenerator
from data_generator import create_data_loaders
import utils


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_amp_settings():
    """
    Determine safe AMP settings based on GPU capability.
    V100 (compute 7.0): no native BF16, FP16 overflows with Gemma → disable AMP
    A100+ (compute 8.0+): BF16 is safe
    """
    if not torch.cuda.is_available():
        return False, torch.float32

    capability = torch.cuda.get_device_capability()
    compute = capability[0] * 10 + capability[1]

    if compute >= 80:
        # A100, H100, etc. — use BF16 (safe for Gemma)
        print(f"  GPU compute {capability[0]}.{capability[1]} → using BF16 autocast")
        return True, torch.bfloat16
    else:
        # V100, T4, etc. — disable autocast entirely (Gemma overflows FP16)
        print(f"  GPU compute {capability[0]}.{capability[1]} → disabling AMP "
              f"(Gemma attention overflows FP16 on V100)")
        return False, torch.float32


def create_optimizer(model, config):
    """Create optimizer with separate param groups."""
    try:
        import bitsandbytes as bnb
        optim_cls = bnb.optim.PagedAdamW8bit
        print("  Using PagedAdamW8bit")
    except ImportError:
        optim_cls = torch.optim.AdamW
        print("  Using standard AdamW")

    projector_params = [
        p for n, p in model.named_parameters()
        if 'projector' in n and p.requires_grad
    ]
    lm_params = [
        p for n, p in model.named_parameters()
        if 'projector' not in n and p.requires_grad
    ]

    param_groups = []
    if projector_params:
        param_groups.append({
            'params': projector_params,
            'lr': config['learning_rate'] * 5,
            'name': 'projector',
        })
    if lm_params:
        param_groups.append({
            'params': lm_params,
            'lr': config['learning_rate'],
            'name': 'lm_lora',
        })

    optimizer = optim_cls(
        param_groups,
        weight_decay=config.get('weight_decay', 0.01),
    )

    for g in param_groups:
        print(f"    {g['name']}: {len(g['params'])} params, "
              f"lr={g['lr']:.2e}")

    return optimizer


def create_scheduler(optimizer, config, num_steps):
    from transformers import get_cosine_schedule_with_warmup

    warmup = config.get('warmup_steps', None)
    if warmup is None:
        warmup = int(num_steps * config.get('warmup_ratio', 0.03))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup,
        num_training_steps=num_steps,
    )
    print(f"  Scheduler: cosine, {warmup} warmup / {num_steps} total")
    return scheduler


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_epoch(model, loader, optimizer, scheduler, scaler, config,
                epoch, use_amp, amp_dtype):
    model.train()
    total_loss = 0.0
    num_steps = 0
    accum = config.get('gradient_accumulation_steps', 8)
    log_freq = config.get('logging_steps', 50)

    optimizer.zero_grad()

    for batch_idx, batch in enumerate(loader):
        try:
            # ── Forward pass with safe AMP ──
            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                outputs = model(
                    vision_embedding_pooled=batch[
                        'vision_embedding_pooled'
                    ],
                    labels=batch['labels'],
                    attention_mask=batch['attention_mask'],
                )
                loss = outputs.loss / accum

            # ── Check for NaN early ──
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  ⚠ NaN/Inf loss at batch {batch_idx}, skipping")
                optimizer.zero_grad()
                continue

            # ── Backward with scaler ──
            scaler.scale(loss).backward()

            if (batch_idx + 1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters()
                     if p.requires_grad],
                    config.get('max_grad_norm', 1.0),
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

                if (batch_idx + 1) % (accum * 20) == 0:
                    clear_memory()

            total_loss += loss.item() * accum
            num_steps += 1

            if (batch_idx + 1) % log_freq == 0:
                avg = total_loss / num_steps
                lr = optimizer.param_groups[0]['lr']
                mem = (torch.cuda.memory_allocated() / 1e9
                       if torch.cuda.is_available() else 0)
                scale_val = scaler.get_scale() if scaler.is_enabled() else 1.0
                print(
                    f"  [E{epoch+1}] "
                    f"Batch {batch_idx+1}/{len(loader)} | "
                    f"Loss: {avg:.4f} | LR: {lr:.2e} | "
                    f"Scale: {scale_val:.0f} | GPU: {mem:.1f}GB"
                )

        except torch.cuda.OutOfMemoryError:
            print(f"  ⚠ OOM at batch {batch_idx}")
            optimizer.zero_grad()
            clear_memory()
            continue

        except Exception as e:
            print(f"  Error batch {batch_idx}: {e}")
            optimizer.zero_grad()
            continue

    # Handle remaining accumulated gradients
    if num_steps > 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            config.get('max_grad_norm', 1.0),
        )
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()

    return total_loss / max(num_steps, 1)


@torch.no_grad()
def validate_epoch(model, loader, config, use_amp, amp_dtype):
    model.eval()
    total_loss = 0.0
    num_steps = 0
    all_preds = []
    all_refs = []

    for batch_idx, batch in enumerate(loader):
        try:
            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                outputs = model(
                    vision_embedding_pooled=batch[
                        'vision_embedding_pooled'
                    ],
                    labels=batch['labels'],
                    attention_mask=batch['attention_mask'],
                )

            loss_val = outputs.loss.item()
            if not (np.isnan(loss_val) or np.isinf(loss_val)):
                total_loss += loss_val
                num_steps += 1

            # Generate for first few batches
            if batch_idx < 10:
                preds = model.generate(
                    batch['vision_embedding_pooled'],
                    max_new_tokens=config.get(
                        'max_new_tokens', 128
                    ),
                )
                # ── FIX: Replace empty/problematic generations ──
                preds = [p.strip() if p.strip() else "no caption generated" for p in preds]
                all_preds.extend(preds)
                all_refs.extend(batch['caption_text'])

        except torch.cuda.OutOfMemoryError:
            clear_memory()
            continue

        except Exception as e:
            print(f"  Val error {batch_idx}: {e}")
            continue

    avg_loss = total_loss / max(num_steps, 1)

    metrics = {'val_loss': avg_loss}
    if all_preds and all_refs:
        metrics.update(utils.compute_all_metrics(
            all_preds, all_refs,
            metrics=['bleu', 'rouge', 'exact_match', 'f1_token', 'bertscore'],
        ))
        utils.print_generation_samples(
            all_preds, all_refs, n=5
        )

    return avg_loss, metrics


def train(start=None, end=None, resume=False):
    set_seed(data_config.get('random_seed', 42))

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_mem = (
            torch.cuda.get_device_properties(0).total_memory / 1e9
        )
        print(f"VRAM: {total_mem:.1f} GB")
        print(f"PyTorch version: {torch.__version__}")

    output_dir = Path(model_config['output_dir'])
    output_dir.mkdir(exist_ok=True, parents=True)

    # ── AMP settings ──
    use_amp, amp_dtype = get_amp_settings()
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)
    print(f"  GradScaler: {'enabled' if use_scaler else 'disabled'}")

    # ── Build tag for filenames ──
    if start is not None or end is not None:
        s = start or 0
        e = end or 'end'
        range_tag = f"{s}_to_{e}"
    else:
        range_tag = "all"

    # ── Logging ──
    log_path = output_dir / f"training_log_{range_tag}.csv"
    if not log_path.exists():
        with log_path.open("w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "val_loss",
                "bleu", "rouge_l", "f1_token",
                "lr", "gpu_gb", "time_min",
                "data_range",
            ])

    # ── Data (auto-builds cache on first run) ──
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_dataset, val_dataset, train_loader, val_loader = \
        create_data_loaders(
            data_config, model_config,
            start=start, end=end,
        )

    vision_dim = train_dataset.get_embedding_dim()
    print(f"Vision embedding dim: {vision_dim}")

    # ── Model ──
    print("\n" + "=" * 60)
    print("CREATING MODEL")
    print("=" * 60)

    model = MedGemmaCaptionGenerator(model_config, vision_dim)

    # ── Optimizer ──
    optimizer = create_optimizer(model, model_config)

    num_steps = (
        len(train_loader)
        // model_config.get('gradient_accumulation_steps', 8)
    ) * model_config['num_epochs']
    scheduler = create_scheduler(
        optimizer, model_config, num_steps
    )

    # ── Resume ──
    start_epoch = 0
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0

    ckpt_path = output_dir / f'best_checkpoint_{range_tag}.pt'

    if resume and ckpt_path.exists():
        print(f"\n  Resuming from: {ckpt_path}")

        ckpt = torch.load(
            ckpt_path, map_location=device, weights_only=False
        )

        model_dir = output_dir / f'best_model_{range_tag}'
        if model_dir.exists():
            model.load(str(model_dir))
            print(f"  Model loaded")

        try:
            optimizer.load_state_dict(ckpt['optimizer_state'])
            scheduler.load_state_dict(ckpt['scheduler_state'])
            scaler.load_state_dict(ckpt['scaler_state'])
            print(f"  Optimizer/scheduler/scaler restored")
        except Exception as e:
            print(f"  ⚠ Could not restore optimizer: {e}")

        best_epoch = ckpt.get('epoch', 0)
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        start_epoch = best_epoch
        patience_counter = ckpt.get('patience_counter', 0)

        print(f"  Resume epoch {start_epoch + 1}, "
              f"best loss: {best_val_loss:.4f}")
        del ckpt
        clear_memory()

    elif resume:
        print(f"  ⚠ No checkpoint at {ckpt_path}, starting fresh")

    # ── Train ──
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)
    print(f"  Range   : [{start or 0}, {end or 'end'})")
    print(f"  Samples : {len(train_dataset):,}")
    print(f"  Epochs  : {start_epoch + 1} → {model_config['num_epochs']}")

    for epoch in range(start_epoch, model_config['num_epochs']):
        t0 = time.time()

        print(f"\n{'─' * 60}")
        print(f"EPOCH {epoch + 1}/{model_config['num_epochs']}")
        print(f"{'─' * 60}")

        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            model_config, epoch, use_amp, amp_dtype,
        )

        val_loss, metrics = validate_epoch(
            model, val_loader, model_config, use_amp, amp_dtype,
        )

        elapsed = (time.time() - t0) / 60
        lr = optimizer.param_groups[0]['lr']
        gpu = (torch.cuda.memory_allocated() / 1e9
               if torch.cuda.is_available() else 0)

        print(f"\n  Train Loss : {train_loss:.4f}")
        print(f"  Val Loss   : {val_loss:.4f}")
        print(f"  BLEU       : {metrics.get('bleu', 0):.4f}")
        print(f"  BERTScore  : {metrics.get('bertscore_f1', 0):.4f}")
        print(f"  ROUGE-L    : {metrics.get('rouge_l', 0):.4f}")
        print(f"  Token F1   : {metrics.get('f1_token', 0):.4f}")
        print(f"  Time       : {elapsed:.1f} min")

        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow([
                epoch + 1, train_loss, val_loss,
                metrics.get('bleu', 0),
                metrics.get('rouge_l', 0),
                metrics.get('bertscore_f1', 0),
                metrics.get('bertscore_precision', 0),
                metrics.get('bertscore_recall', 0),
                metrics.get('f1_token', 0),
                lr, gpu, elapsed,
                f"[{start or 0},{end or 'end'})",
            ])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0
            print(f"  ★ New best: {best_val_loss:.4f} at epoch {best_epoch}")

            model.save(str(output_dir / f'best_model_{range_tag}'))

            checkpoint = {
                'epoch': best_epoch,
                'best_val_loss': float(best_val_loss),
                'train_loss': float(train_loss),
                'val_metrics': {
                    k: float(v) if isinstance(v, (float, np.floating)) else v
                    for k, v in metrics.items()
                },
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'scaler_state': scaler.state_dict(),
                'patience_counter': patience_counter,
                'data_range': {'start': start, 'end': end},
                'num_train_samples': len(train_dataset),
                'model_config': model_config,
            }
            torch.save(checkpoint, ckpt_path)
            print(f"  Saved: {ckpt_path}")
        else:
            patience_counter += 1
            print(f"  No improvement ({patience_counter}/"
                  f"{model_config.get('early_stopping_patience', 10)})")

        if patience_counter >= model_config.get('early_stopping_patience', 10):
            print("\n  Early stopping!")
            break

        clear_memory()

    # ── Final summary ──
    import json as json_lib

    if ckpt_path.exists():
        best_ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        best_metrics = best_ckpt.get('val_metrics', {})
    else:
        best_metrics = {}

    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Data range    : [{start or 0}, {end or 'end'})")
    print(f"  Train samples : {len(train_dataset):,}")
    print(f"  Best epoch    : {best_epoch}")
    print(f"  Best val loss : {best_val_loss:.4f}")
    print(f"  BLEU          : {best_metrics.get('bleu', 0):.4f}")
    print(f"  ROUGE-L       : {best_metrics.get('rouge_l', 0):.4f}")
    print(f"  Checkpoint    : {ckpt_path}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='MedGemma Caption Training'
    )
    parser.add_argument(
        '--start', type=int, default=None,
        help='First sample index (inclusive). Default: 0'
    )
    parser.add_argument(
        '--end', type=int, default=None,
        help='Last sample index (exclusive). Default: all'
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Resume from checkpoint'
    )
    args = parser.parse_args()

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_mem = (
            torch.cuda.get_device_properties(0).total_memory / 1e9
        )
        print(f"VRAM: {total_mem:.1f} GB")

    train(
        start=args.start,
        end=args.end,
        resume=args.resume,
    )