import torch
import numpy as np
import os
import time
import csv
import random
import json
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, LambdaLR
from sklearn.model_selection import train_test_split
import warnings

from model import MedCaptionVQANet, BinaryCrossEntropyLoss, CrossEntropyLoss, FocalLoss
from data_generator import CaptionVQADataGenerator
from config import data_config, model_config
import utils


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================================================================
# ANSWERS DICTIONARY
# ================================================================
def setup_answers_dict(data_config, model_config):
    """Build or load answers dict. Set n_classes."""

    if model_config['is_binary']:
        print("\nBinary mode - no answers dictionary needed")
        model_config['n_classes'] = 1
        return {}, {}

    classes_file = data_config['output_classes_file']

    if data_config.get('rebuild_answers_dict', True):
        print("\nBuilding answers dictionary from data...")
        answers_dict = utils.build_answers_dict_from_data(
            data_config, save_path=classes_file
        )
    else:
        print(f"\nLoading answers dictionary from: {classes_file}")
        answers_dict = utils.load_answers_dict(classes_file)
        missing, _ = utils.verify_answers_dict(answers_dict, data_config)
        if missing:
            print(f"Warning: {len(missing)} answers missing - rebuilding...")
            answers_dict = utils.build_answers_dict_from_data(
                data_config, save_path=classes_file
            )

    n_classes = len(answers_dict)
    model_config['n_classes'] = n_classes

    inv_answers_dict = {v: k for k, v in answers_dict.items()}

    print(f"  {n_classes} classes")
    print(f"  n_classes set to {n_classes}")

    return answers_dict, inv_answers_dict


# ================================================================
# CHECKPOINT SAVING / LOADING
# ================================================================
def save_checkpoint(model, optimizer, epoch, val_acc, val_loss,
                    model_config, save_path, extra=None):
    """Save model checkpoint with metadata."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'val_loss': val_loss,
        'n_classes': model_config['n_classes'],
        'is_binary': model_config.get('is_binary', False),
    }
    if extra is not None:
        checkpoint.update(extra)
    torch.save(checkpoint, save_path)


def load_best_checkpoint(model, checkpoint_path, device):
    """Load best model weights from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  Loaded checkpoint from epoch {checkpoint['epoch'] + 1} "
          f"(val_acc={checkpoint['val_acc']:.4f})")
    return checkpoint


# ================================================================
# DATA LOADING + SPLITTING
# ================================================================
def load_and_split_data(data_config):
    seed = data_config.get('random_seed', 42)
    sep = data_config.get('metadata_separator', '|')
    split_ratio = data_config.get('train_val_split_ratio', 0.9)

    print("=" * 60)
    print("LOADING AND SPLITTING DATA")
    print("=" * 60)

    train_meta = pd.read_csv(
        data_config['train_metadata_path'], encoding='latin1', sep=sep
    )
    val_meta = pd.read_csv(
        data_config['val_metadata_path'], encoding='latin1', sep=sep
    )
    print(f"Train metadata: {len(train_meta)}, Val metadata: {len(val_meta)}")

    combined = pd.concat([train_meta, val_meta], ignore_index=True)
    combined = combined.sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"Combined: {len(combined)} samples")

    captions_df = pd.read_csv(data_config['captions_file'], encoding='utf-8')
    captions_df['Image_ID'] = captions_df['Image_ID'].astype(str).str.strip()

    merged = combined.merge(captions_df, on='Image_ID', how='left')

    missing = merged['Caption'].isna().sum()
    if missing > 0:
        print(f"Warning: {missing} samples missing captions -> default fill")
        merged['Caption'] = merged['Caption'].fillna('Medical image showing anatomical structures.')

    print(f"Merged: {len(merged)} samples, {merged['Answer'].nunique()} classes")

    # Stratified split
    class_counts = merged['Answer'].value_counts()
    min_needed = max(2, int(np.ceil(1.0 / (1.0 - split_ratio))))

    valid_cls = class_counts[class_counts >= min_needed].index
    stratifiable = merged[merged['Answer'].isin(valid_cls)].copy()
    non_stratifiable = merged[~merged['Answer'].isin(valid_cls)].copy()

    if len(non_stratifiable) > 0:
        print(f"  {len(non_stratifiable)} rare-class samples -> added to train")

    try:
        train_strat, val_strat = train_test_split(
            stratifiable, test_size=1.0 - split_ratio,
            stratify=stratifiable['Answer'], random_state=seed
        )
        train_df = pd.concat([train_strat, non_stratifiable], ignore_index=True)
        val_df = val_strat.reset_index(drop=True)
    except Exception as e:
        print(f"Warning: Stratified split failed ({e}), random split")
        train_df, val_df = train_test_split(
            merged, test_size=1.0 - split_ratio, random_state=seed
        )

    train_df = train_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    val_df = val_df.sample(frac=1, random_state=seed).reset_index(drop=True)

    print(f"  Train: {len(train_df)} ({train_df['Answer'].nunique()} classes)")
    print(f"  Val  : {len(val_df)} ({val_df['Answer'].nunique()} classes)")

    return train_df, val_df


def create_data_loaders(data_config, model_config, answers_dict,
                        train_df=None, val_df=None):
    print("Creating data loaders...")

    if train_df is None or val_df is None:
        train_df, val_df = load_and_split_data(data_config)

    n_classes = model_config['n_classes']

    train_dataset = CaptionVQADataGenerator(
        data_config, mode='train', dataframe=train_df,
        answers_dict=answers_dict, n_classes=n_classes
    )
    val_dataset = CaptionVQADataGenerator(
        data_config, mode='val', dataframe=val_df,
        answers_dict=answers_dict, n_classes=n_classes
    )

    train_loader = DataLoader(
        dataset=train_dataset, batch_size=model_config['batch_size'],
        num_workers=model_config['num_workers'],
        pin_memory=torch.cuda.is_available(), shuffle=True, drop_last=True
    )
    # drop_last=False for validation so no samples are discarded
    val_loader = DataLoader(
        dataset=val_dataset, batch_size=model_config['batch_size'],
        num_workers=model_config['num_workers'],
        pin_memory=torch.cuda.is_available(), shuffle=False, drop_last=False
    )

    print(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches")
    return train_dataset, val_dataset, train_loader, val_loader


# ================================================================
# MODEL, LOSS, OPTIMIZER
# ================================================================
def create_model_and_loss(model_config, device):
    print("Creating model...")
    model = MedCaptionVQANet(model_config).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params    : {total:,}")
    print(f"  Trainable params: {trainable:,}")
    print(f"  n_classes       : {model_config['n_classes']}")

    if model_config['n_classes'] == 1:
        # Model returns raw logits; BCEWithLogitsLoss applies sigmoid
        loss_fn = BinaryCrossEntropyLoss().to(device)
        print("  Loss: BCEWithLogitsLoss (sigmoid applied in loss)")
    else:
        loss_fn = CrossEntropyLoss(
            label_smoothing=model_config.get('label_smoothing', 0.0)
        ).to(device)
        print(f"  Loss: CrossEntropy (smoothing={model_config.get('label_smoothing', 0.0)})")

    return model, loss_fn


def create_optimizer_and_scheduler(model, model_config, num_training_steps=None):
    bert_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bert_model' in name:
            bert_params.append(param)
        else:
            head_params.append(param)

    bert_lr = model_config.get('bert_learning_rate', 2e-5)
    head_lr = model_config.get('learning_rate', 5e-5)

    optimizer = torch.optim.AdamW([
        {'params': bert_params, 'lr': bert_lr, 'weight_decay': model_config.get('weight_decay', 1e-4)},
        {'params': head_params, 'lr': head_lr, 'weight_decay': model_config.get('weight_decay', 1e-4)},
    ])

    scheduler_type = model_config.get('scheduler_type', 'cosine_warmup')

    if scheduler_type == 'cosine_warmup' and num_training_steps is not None:
        # Use warmup_steps if set, otherwise use warmup_ratio
        warmup_steps = model_config.get('warmup_steps', None)
        if warmup_steps is None:
            warmup_ratio = model_config.get('warmup_ratio', 0.1)
            warmup_steps = int(warmup_ratio * num_training_steps)
        warmup_steps = max(1, min(warmup_steps, num_training_steps // 2))

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, num_training_steps - warmup_steps))
            return max(0.01, 0.5 * (1.0 + np.cos(np.pi * progress)))

        scheduler = LambdaLR(optimizer, lr_lambda)
        scheduler_step_per = 'batch'
        print(f"  Scheduler: cosine_warmup (warmup={warmup_steps} steps / {num_training_steps} total)")
    elif scheduler_type == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=model_config['num_epochs'], eta_min=head_lr * 0.01)
        scheduler_step_per = 'epoch'
    else:
        scheduler = None
        scheduler_step_per = None

    return optimizer, scheduler, scheduler_step_per


def move_batch_to_device(batch, device, n_classes):
    """
    Move batch to device with the label dtype the loss expects.
    Binary labels -> float (for BCEWithLogitsLoss)
    Multiclass labels -> long (for CrossEntropyLoss)
    """
    caption_input, question_input, labels = batch
    caption_input = {
        'input_ids': caption_input['input_ids'].to(device),
        'attention_mask': caption_input['attention_mask'].to(device)
    }
    question_input = {
        'input_ids': question_input['input_ids'].to(device),
        'attention_mask': question_input['attention_mask'].to(device)
    }
    if n_classes == 1:
        labels = labels.to(device, dtype=torch.float)
    else:
        labels = labels.to(device, dtype=torch.long)
    return caption_input, question_input, labels


# ================================================================
# ACCURACY COMPUTATION
# ================================================================
def compute_accuracy(logits, labels, n_classes):
    """
    For binary mode, apply sigmoid to the raw logits before rounding.
    """
    if n_classes == 1:
        # Apply sigmoid since model returns raw logits
        pred = torch.round(torch.sigmoid(logits)).detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        return utils.binary_classification_accuracy(pred, labels_np)
    else:
        logits_np = logits.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        return utils.multiclass_classification_accuracy(logits_np, labels_np)


# ================================================================
# TRAINING + VALIDATION
# ================================================================
def train_epoch(model, train_loader, optimizer, loss_fn, device, model_config,
                scheduler=None, scheduler_step_per=None):
    model.train()
    total_loss = 0
    total_acc = 0
    num_batches = 0
    n_classes = model_config['n_classes']
    log_freq = model_config.get('log_frequency', 50)

    for batch_idx, batch in enumerate(train_loader):
        try:
            caption_input, question_input, labels = move_batch_to_device(
                batch, device, n_classes
            )

            optimizer.zero_grad()
            logits = model(caption_input, question_input)
            loss = loss_fn(logits, labels)
            loss.backward()

            if model_config.get('gradient_clip_value'):
                torch.nn.utils.clip_grad_norm_(model.parameters(), model_config['gradient_clip_value'])
            optimizer.step()

            if scheduler and scheduler_step_per == 'batch':
                scheduler.step()

            acc = compute_accuracy(logits, labels, n_classes)
            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

            if (batch_idx + 1) % log_freq == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)}: "
                      f"Loss={total_loss/num_batches:.4f}, Acc={total_acc/num_batches:.4f}")

        except Exception as e:
            print(f"Error batch {batch_idx}: {e}")
            continue

    return total_loss / max(num_batches, 1), total_acc / max(num_batches, 1)


def evaluate_clean_train_accuracy(model, train_loader, loss_fn, device,
                                   model_config, max_batches=50):
    model.eval()
    total_loss = 0
    total_acc = 0
    num_batches = 0
    n_classes = model_config['n_classes']

    with torch.no_grad():
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx >= max_batches:
                break
            try:
                caption_input, question_input, labels = move_batch_to_device(
                    batch, device, n_classes
                )
                logits = model(caption_input, question_input)
                loss = loss_fn(logits, labels)
                acc = compute_accuracy(logits, labels, n_classes)
                total_loss += loss.item()
                total_acc += acc
                num_batches += 1
            except Exception as e:
                print(f"Error clean train batch {batch_idx}: {e}")
                continue

    model.train()
    return total_loss / max(num_batches, 1), total_acc / max(num_batches, 1)


def validate_epoch(model, val_loader, loss_fn, device, model_config):
    model.eval()
    total_loss = 0
    total_acc = 0
    num_batches = 0
    n_classes = model_config['n_classes']

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            try:
                caption_input, question_input, labels = move_batch_to_device(
                    batch, device, n_classes
                )
                logits = model(caption_input, question_input)
                loss = loss_fn(logits, labels)
                acc = compute_accuracy(logits, labels, n_classes)
                total_loss += loss.item()
                total_acc += acc
                num_batches += 1
            except Exception as e:
                print(f"Error val batch {batch_idx}: {e}")
                continue

    return total_loss / max(num_batches, 1), total_acc / max(num_batches, 1)


# ================================================================
# PREDICTION SAVING
# ================================================================
def save_predictions(model, val_loader, device, model_config, val_dataset,
                     output_path):
    """
    Save predictions CSV.
    Uses a running sample index, so a smaller last batch (drop_last=False) is
    handled. Applies sigmoid for binary predictions (the model returns raw logits).
    """
    print(f"\nGenerating predictions...")

    model.eval()
    inv_dict = val_dataset.inv_answers_dict
    is_binary = model_config['n_classes'] == 1
    n_classes = model_config['n_classes']
    results = []

    # Global sample counter, so batches of different sizes are handled
    global_idx = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            try:
                caption_input, question_input, labels = move_batch_to_device(
                    batch, device, n_classes
                )
                logits = model(caption_input, question_input)

                if is_binary:
                    # Apply sigmoid to raw logits
                    probs = torch.sigmoid(logits)
                    preds = torch.round(probs).detach().cpu().numpy().flatten().astype(int)
                    labels_np = labels.detach().cpu().numpy().flatten().astype(int)
                else:
                    preds = np.argmax(logits.detach().cpu().numpy(), axis=1)
                    labels_np = labels.detach().cpu().numpy().flatten().astype(int)

                batch_size = len(preds)

                for i in range(batch_size):
                    if global_idx < len(val_dataset):
                        try:
                            info = val_dataset.get_sample_info(global_idx)
                            image_id = info['image_id']
                            question = info['question']
                            gt_answer_text = info['answer']
                        except Exception:
                            image_id = f"sample_{global_idx}"
                            question = ""
                            gt_answer_text = ""
                    else:
                        image_id = f"sample_{global_idx}"
                        question = ""
                        gt_answer_text = ""

                    gt_label = int(labels_np[i])
                    pred_label = int(preds[i])

                    if is_binary:
                        pred_answer_text = "yes" if pred_label == 1 else "no"
                    else:
                        pred_answer_text = inv_dict.get(pred_label, f"unknown_{pred_label}")

                    results.append({
                        'Image_ID': image_id,
                        'Question': question,
                        'Ground_Truth_Answer': gt_answer_text,
                        'Predicted_Answer': pred_answer_text,
                        'Ground_Truth_Label': gt_label,
                        'Predicted_Label': pred_label,
                    })

                    global_idx += 1

            except Exception as e:
                print(f"Error prediction batch {batch_idx}: {e}")
                # Still advance the global index for the failed batch
                try:
                    batch_size_estimate = len(batch[2])  # labels tensor
                    global_idx += batch_size_estimate
                except Exception:
                    pass
                continue

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False, encoding='utf-8')

    # Print summary
    total = len(results_df)
    correct = (results_df['Ground_Truth_Label'] == results_df['Predicted_Label']).sum()
    accuracy = correct / total if total > 0 else 0

    print(f"\n{'-' * 50}")
    print(f"PREDICTION SUMMARY")
    print(f"{'-' * 50}")
    print(f"  Total       : {total}")
    print(f"  Correct     : {correct}")
    print(f"  Accuracy    : {accuracy:.4f}")
    print(f"  Saved to    : {output_path}")

    if not is_binary and total > 0:
        print(f"\n  Top 10 classes:")
        class_acc = results_df.groupby('Ground_Truth_Answer').apply(
            lambda g: pd.Series({
                'Total': len(g),
                'Correct': (g['Ground_Truth_Label'] == g['Predicted_Label']).sum()
            })
        )
        class_acc['Accuracy'] = class_acc['Correct'] / class_acc['Total']
        class_acc = class_acc.sort_values('Total', ascending=False)
        for answer, row in class_acc.head(10).iterrows():
            print(f"    {answer:30s}: {row['Correct']:3.0f}/{row['Total']:3.0f} "
                  f"({row['Accuracy']:.2%})")

    print(f"{'-' * 50}\n")
    return results_df


# ================================================================
# SINGLE MODEL TRAINING
# ================================================================
def train_caption_vqa():
    set_seed(data_config.get('random_seed', 42))

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    output_dir = Path(model_config['output_dir'])
    output_dir.mkdir(exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(exist_ok=True)

    # Step 0: Answers dictionary
    answers_dict, inv_answers_dict = setup_answers_dict(data_config, model_config)

    # Save answers dict
    dict_path = output_dir / "answers_dict_used.json"
    with open(dict_path, 'w') as f:
        json.dump(answers_dict, f, indent=2)

    # Setup log
    log_path = output_dir / "caption_vqa_training_log.csv"
    if not log_path.exists():
        with log_path.open("w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "train_loss", "train_acc",
                "train_clean_loss", "train_clean_acc",
                "val_loss", "val_acc", "bert_lr", "head_lr", "is_best"
            ])

    # Step 1: Data
    train_df, val_df = load_and_split_data(data_config)

    # Step 2: Loaders
    train_dataset, val_dataset, train_loader, val_loader = create_data_loaders(
        data_config, model_config, answers_dict, train_df, val_df
    )

    # Step 3: Model
    model, loss_fn = create_model_and_loss(model_config, device)
    num_steps = len(train_loader) * model_config['num_epochs']
    optimizer, scheduler, scheduler_step_per = create_optimizer_and_scheduler(
        model, model_config, num_steps
    )

    best_val_acc = 0
    best_epoch = 0
    patience_counter = 0
    freeze_bert_epochs = model_config.get('freeze_bert_epochs', 2)

    best_model_path = checkpoints_dir / "best_model.pt"
    last_model_path = checkpoints_dir / "last_model.pt"

    # Step 4: Train
    for epoch in range(model_config['num_epochs']):
        epoch_start = time.time()
        print(f"\nEpoch {epoch + 1}/{model_config['num_epochs']}")
        print("-" * 50)

        if epoch == freeze_bert_epochs:
            print(">>> Unfreezing ALL BERT layers <<<")
            model.unfreeze_bert_fully()
            remaining = len(train_loader) * (model_config['num_epochs'] - epoch)
            optimizer, scheduler, scheduler_step_per = create_optimizer_and_scheduler(
                model, model_config, remaining
            )

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, loss_fn, device, model_config,
            scheduler, scheduler_step_per
        )

        train_clean_loss, train_clean_acc = 0, 0
        if model_config.get('log_clean_train_acc', True):
            train_clean_loss, train_clean_acc = evaluate_clean_train_accuracy(
                model, train_loader, loss_fn, device, model_config, 50
            )

        val_loss, val_acc = validate_epoch(model, val_loader, loss_fn, device, model_config)

        if scheduler and scheduler_step_per == 'epoch':
            scheduler.step()

        bert_lr = optimizer.param_groups[0]['lr']
        head_lr = optimizer.param_groups[1]['lr']
        t = time.time() - epoch_start

        print(f"  Train      : Loss={train_loss:.4f} Acc={train_acc:.4f}")
        print(f"  Clean Train: Loss={train_clean_loss:.4f} Acc={train_clean_acc:.4f}")
        print(f"  Val        : Loss={val_loss:.4f} Acc={val_acc:.4f}")
        print(f"  LR: BERT={bert_lr:.2e} Head={head_lr:.2e} Time={t:.1f}s")

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            save_checkpoint(
                model, optimizer, epoch, val_acc, val_loss,
                model_config, best_model_path,
                extra={'train_acc': train_acc, 'train_loss': train_loss}
            )
            print(f"  * Best val accuracy: {best_val_acc:.4f} - checkpoint saved")
        else:
            patience_counter += 1

        save_checkpoint(
            model, optimizer, epoch, val_acc, val_loss,
            model_config, last_model_path
        )

        with log_path.open("a", newline="") as f:
            csv.writer(f).writerow([
                epoch, train_loss, train_acc,
                train_clean_loss, train_clean_acc,
                val_loss, val_acc, bert_lr, head_lr, int(is_best)
            ])

        if patience_counter >= model_config.get('early_stopping_patience', 10):
            print(f"Early stopping after {patience_counter} epochs without improvement")
            break

    # Step 5: Load best model & save predictions
    print("\n" + "=" * 60)
    print(f"Loading BEST model (epoch {best_epoch + 1}, val_acc={best_val_acc:.4f})")
    print("=" * 60)
    load_best_checkpoint(model, best_model_path, device)

    print("\nSaving predictions from best model...")
    pred_path = output_dir / "val_predictions.csv"
    save_predictions(model, val_loader, device, model_config, val_dataset, str(pred_path))

    print(f"\nDone! Best val accuracy: {best_val_acc:.4f} (epoch {best_epoch + 1})")
    print(f"  Log         : {log_path}")
    print(f"  Predictions : {pred_path}")
    print(f"  Answers dict: {dict_path}")
    print(f"  Best model  : {best_model_path}")
    print(f"  Last model  : {last_model_path}")


# ================================================================
# TRAINING WITH DIFFERENT SAMPLE SIZES
# ================================================================
def train_with_different_sample_sizes():
    set_seed(data_config.get('random_seed', 42))

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    output_dir = Path(model_config['output_dir'])
    output_dir.mkdir(exist_ok=True)
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints_sample_sizes"
    checkpoints_dir.mkdir(exist_ok=True)

    # Step 0: Answers dictionary
    answers_dict, inv_answers_dict = setup_answers_dict(data_config, model_config)

    dict_path = output_dir / "answers_dict_used.json"
    with open(dict_path, 'w') as f:
        json.dump(answers_dict, f, indent=2)

    # Logs
    log_path = output_dir / "training_metrics_sample_sizes.csv"
    if not log_path.exists():
        with log_path.open("w", newline="") as f:
            csv.writer(f).writerow([
                "sample_size", "epoch", "train_loss", "train_acc",
                "train_clean_loss", "train_clean_acc",
                "val_loss", "val_acc", "bert_lr", "head_lr", "is_best"
            ])

    summary_path = output_dir / "sample_size_summary.csv"
    if not summary_path.exists():
        with summary_path.open("w", newline="") as f:
            csv.writer(f).writerow([
                "sample_size", "num_train_samples", "num_classes",
                "best_val_acc", "best_epoch", "total_epochs", "checkpoint_path"
            ])

    # Step 1: Load + split once
    train_df, val_df = load_and_split_data(data_config)

    n_classes = model_config['n_classes']

    val_dataset = CaptionVQADataGenerator(
        data_config, mode='val', dataframe=val_df,
        answers_dict=answers_dict, n_classes=n_classes
    )
    # drop_last=False for validation
    val_loader = DataLoader(
        dataset=val_dataset, batch_size=model_config['batch_size'],
        num_workers=model_config['num_workers'],
        pin_memory=torch.cuda.is_available(), shuffle=False, drop_last=False
    )
    print(f"Val loader: {len(val_loader)} batches (fixed)\n")

    sample_sizes = [
        0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
        0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0
    ]

    all_results = {}

    for sample_size in sample_sizes:
        print(f"\n{'='*60}")
        print(f"TRAINING WITH {sample_size*100:.0f}% DATA")
        print(f"{'='*60}")

        seed = data_config.get('random_seed', 42)
        size_label = f"{int(sample_size * 100):03d}pct"

        best_model_path = checkpoints_dir / f"best_model_{size_label}.pt"

        # Subset
        if sample_size < 1.0:
            num_samples = int(sample_size * len(train_df))
            class_counts = train_df['Answer'].value_counts()
            valid_cls = class_counts[class_counts >= 2].index
            stratifiable = train_df[train_df['Answer'].isin(valid_cls)]
            non_stratifiable = train_df[~train_df['Answer'].isin(valid_cls)]

            try:
                subset_df, _ = train_test_split(
                    stratifiable, train_size=min(num_samples, len(stratifiable)),
                    stratify=stratifiable['Answer'], random_state=seed
                )
                rare_keep = int(sample_size * len(non_stratifiable))
                if rare_keep > 0:
                    rare = non_stratifiable.sample(
                        n=min(rare_keep, len(non_stratifiable)), random_state=seed
                    )
                    subset_df = pd.concat([subset_df, rare], ignore_index=True)
            except Exception:
                subset_df = train_df.sample(n=num_samples, random_state=seed)

            subset_df = subset_df.sample(frac=1, random_state=seed).reset_index(drop=True)
        else:
            subset_df = train_df.copy()

        print(f"Samples: {len(subset_df)}, Classes: {subset_df['Answer'].nunique()}")

        train_dataset = CaptionVQADataGenerator(
            data_config, mode='train', dataframe=subset_df,
            answers_dict=answers_dict, n_classes=n_classes
        )
        train_loader = DataLoader(
            dataset=train_dataset, batch_size=model_config['batch_size'],
            num_workers=model_config['num_workers'],
            pin_memory=torch.cuda.is_available(), shuffle=True, drop_last=True
        )

        # Fresh model
        model, loss_fn = create_model_and_loss(model_config, device)
        num_steps = len(train_loader) * model_config['num_epochs']
        optimizer, scheduler, scheduler_step_per = create_optimizer_and_scheduler(
            model, model_config, num_steps
        )

        best_val_acc = 0
        best_epoch = 0
        patience_counter = 0
        freeze_bert_epochs = model_config.get('freeze_bert_epochs', 2)

        for epoch in range(model_config['num_epochs']):
            epoch_start = time.time()
            print(f"\nEpoch {epoch+1}/{model_config['num_epochs']}")

            if epoch == freeze_bert_epochs:
                print(">>> Unfreezing BERT <<<")
                model.unfreeze_bert_fully()
                remaining = len(train_loader) * (model_config['num_epochs'] - epoch)
                optimizer, scheduler, scheduler_step_per = create_optimizer_and_scheduler(
                    model, model_config, remaining
                )

            train_loss, train_acc = train_epoch(
                model, train_loader, optimizer, loss_fn, device, model_config,
                scheduler, scheduler_step_per
            )

            train_clean_loss, train_clean_acc = 0, 0
            if model_config.get('log_clean_train_acc', True):
                train_clean_loss, train_clean_acc = evaluate_clean_train_accuracy(
                    model, train_loader, loss_fn, device, model_config,
                    min(50, len(train_loader))
                )

            val_loss, val_acc = validate_epoch(model, val_loader, loss_fn, device, model_config)

            if scheduler and scheduler_step_per == 'epoch':
                scheduler.step()

            bert_lr = optimizer.param_groups[0]['lr']
            head_lr = optimizer.param_groups[1]['lr']
            t = time.time() - epoch_start

            print(f"  Train: Loss={train_loss:.4f} Acc={train_acc:.4f} "
                  f"Clean={train_clean_acc:.4f}")
            print(f"  Val  : Loss={val_loss:.4f} Acc={val_acc:.4f} Time={t:.1f}s")

            is_best = val_acc > best_val_acc
            if is_best:
                best_val_acc = val_acc
                best_epoch = epoch
                patience_counter = 0

                save_checkpoint(
                    model, optimizer, epoch, val_acc, val_loss,
                    model_config, best_model_path,
                    extra={
                        'sample_size': sample_size,
                        'num_train_samples': len(subset_df),
                        'train_acc': train_acc,
                        'train_loss': train_loss,
                    }
                )
                print(f"  * Best: {best_val_acc:.4f} - checkpoint saved")
            else:
                patience_counter += 1

            with log_path.open("a", newline="") as f:
                csv.writer(f).writerow([
                    sample_size, epoch, train_loss, train_acc,
                    train_clean_loss, train_clean_acc,
                    val_loss, val_acc, bert_lr, head_lr, int(is_best)
                ])

            if patience_counter >= model_config.get('early_stopping_patience', 10):
                print(f"Early stopping")
                break

        # Load best model & save predictions for this sample size
        print(f"\nLoading BEST model for {sample_size*100:.0f}% "
              f"(epoch {best_epoch + 1}, val_acc={best_val_acc:.4f})")
        load_best_checkpoint(model, best_model_path, device)

        pred_path = predictions_dir / f"val_predictions_{size_label}.csv"
        results_df = save_predictions(
            model, val_loader, device, model_config, val_dataset, str(pred_path)
        )

        total_epochs = epoch + 1
        with summary_path.open("a", newline="") as f:
            csv.writer(f).writerow([
                sample_size, len(subset_df), subset_df['Answer'].nunique(),
                best_val_acc, best_epoch, total_epochs, str(best_model_path)
            ])

        all_results[sample_size] = best_val_acc
        print(f"Done: {sample_size*100:.0f}% -> Best={best_val_acc:.4f} "
              f"(epoch {best_epoch + 1})")

        del model, optimizer, scheduler, train_dataset, train_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final summary
    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 60)
    print(f"\n{'Size':>8} | {'Val Acc':>8}")
    print("-" * 20)
    for size in sample_sizes:
        if size in all_results:
            print(f"  {size*100:4.0f}%  | {all_results[size]:.4f}")

    print(f"\nFiles:")
    print(f"  Per-epoch log : {log_path}")
    print(f"  Summary       : {summary_path}")
    print(f"  Predictions   : {predictions_dir}")
    print(f"  Checkpoints   : {checkpoints_dir}")


# ================================================================
# ENTRY POINT
# ================================================================
if __name__ == '__main__':
    # The functions above are used by run_medcapvqa.py (official train / validation / test files)
    # and by the runners. train_caption_vqa() re-splits train + validation 90/10 and has no test
    # set, so it is not the protocol of the paper; use run_medcapvqa.py.
    import runpy
    runpy.run_path(str(Path(__file__).with_name('run_medcapvqa.py')), run_name='__main__')