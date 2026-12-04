import pandas as pd
import numpy as np
import json
import torch
from sklearn.metrics import precision_score, recall_score, f1_score


# ================================================================
# METRICS
# ================================================================

def multiclass_precision(logits, labels, average='macro'):
    """Compute precision for multiclass classification."""
    preds = np.argmax(logits, axis=1)
    labels = labels.flatten().astype(int)
    return precision_score(labels, preds, average=average, zero_division=0)


def multiclass_recall(logits, labels, average='macro'):
    """Compute recall for multiclass classification."""
    preds = np.argmax(logits, axis=1)
    labels = labels.flatten().astype(int)
    return recall_score(labels, preds, average=average, zero_division=0)


def multiclass_f1(logits, labels, average='macro'):
    """Compute F1 score for multiclass classification."""
    preds = np.argmax(logits, axis=1)
    labels = labels.flatten().astype(int)
    return f1_score(labels, preds, average=average, zero_division=0)


def binary_classification_accuracy(pred, ground_truth):
    """
    Calculate binary classification accuracy.
    """
    pred = np.round(np.asarray(pred).flatten()).astype(int)
    ground_truth = np.round(np.asarray(ground_truth).flatten()).astype(int)
    return np.mean(pred == ground_truth)


def multiclass_classification_accuracy(logits, ground_truth, k=1):
    """
    Calculate multiclass classification accuracy with top-k support.
    """
    n_samples = logits.shape[0]
    # Ensure ground_truth is integer
    ground_truth = np.asarray(ground_truth).flatten().astype(int)

    if k == 1:
        prediction = np.argmax(logits, axis=1)
        return np.mean(prediction == ground_truth)
    else:
        max_idx = np.argsort(-1 * logits, 1)[:, :k]
        ground_truth_2d = ground_truth.reshape(-1, 1)
        correct_predictions = np.any(max_idx == ground_truth_2d, axis=1)
        return np.sum(correct_predictions) / n_samples


# ================================================================
# ANSWERS DICTIONARY
# ================================================================

def build_answers_dict_from_data(data_config, save_path=None):
    """
    Build answers dictionary directly from the training + validation data.
    Ensures ALL answer classes are represented.
    """
    sep = data_config.get('metadata_separator', '|')

    train_meta = pd.read_csv(
        data_config['train_metadata_path'], encoding='latin1', sep=sep
    )
    val_meta = pd.read_csv(
        data_config['val_metadata_path'], encoding='latin1', sep=sep
    )

    combined = pd.concat([train_meta, val_meta], ignore_index=True)

    all_answers = combined['Answer'].fillna('').astype(str).str.strip()
    all_answers = all_answers[all_answers != '']
    unique_answers = sorted(all_answers.unique())

    answers_dict = {answer: idx for idx, answer in enumerate(unique_answers)}

    print(f"\nBuilt answers dictionary:")
    print(f"  Total unique answers: {len(answers_dict)}")
    print(f"  Sample entries:")
    for i, (answer, idx) in enumerate(list(answers_dict.items())[:10]):
        print(f"    '{answer}' -> {idx}")
    if len(answers_dict) > 10:
        print(f"    ... and {len(answers_dict) - 10} more")

    if save_path:
        with open(save_path, 'w') as f:
            json.dump(answers_dict, f, indent=2)
        print(f"  Saved to: {save_path}")

    return answers_dict


def verify_answers_dict(answers_dict, data_config):
    """
    Verify that the answers dictionary covers all answers in the data.
    Returns (missing, extra) answer sets.
    """
    sep = data_config.get('metadata_separator', '|')

    train_meta = pd.read_csv(
        data_config['train_metadata_path'], encoding='latin1', sep=sep
    )
    val_meta = pd.read_csv(
        data_config['val_metadata_path'], encoding='latin1', sep=sep
    )

    combined = pd.concat([train_meta, val_meta], ignore_index=True)
    all_answers = set(combined['Answer'].fillna('').astype(str).str.strip().unique())
    all_answers.discard('')

    dict_answers = set(answers_dict.keys())

    missing = all_answers - dict_answers
    extra = dict_answers - all_answers

    print(f"\nAnswers Dictionary Verification:")
    print(f"  Answers in data      : {len(all_answers)}")
    print(f"  Answers in dictionary: {len(dict_answers)}")
    print(f"  Missing from dict    : {len(missing)}")
    print(f"  Extra in dict        : {len(extra)}")

    if missing:
        print(f"\n  Warning: MISSING ANSWERS (in data but NOT in dict):")
        for ans in sorted(missing):
            count = len(combined[combined['Answer'] == ans])
            print(f"    '{ans}' ({count} samples)")

    if not missing:
        print(f"  All data answers are covered by the dictionary")

    return missing, extra


def load_answers_dict(answers_dict_file):
    """Load answers dictionary from JSON file with basic validation."""
    with open(answers_dict_file, 'r') as f:
        answers_dict = json.load(f)
    # Basic validation
    assert all(isinstance(v, int) for v in answers_dict.values()), \
        "All values in answers_dict must be integers"
    return answers_dict


# ================================================================
# MODEL DIAGNOSTICS
# ================================================================

def print_model_summary(model, input_shapes=None):
    """Print model summary with parameter counts"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    print(f"Model: {model.__class__.__name__}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    if input_shapes:
        print(f"Expected input shapes: {input_shapes}")
    print("=" * 60)


def count_parameters_by_module(model):
    """Print parameter count per top-level module"""
    print("\nParameters by module:")
    print("-" * 50)
    for name, module in model.named_children():
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        print(f"  {name:30s}: {total:>10,} total | {trainable:>10,} trainable")
    print("-" * 50)
