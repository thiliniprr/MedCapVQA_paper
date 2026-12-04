import numpy as np
import re
from collections import Counter

def compute_bertscore(predictions, references):
    """Compute BERTScore using roberta-large with slow tokenizer."""
    try:
        from bert_score import score

        # ── Filter empty strings ──
        valid_pairs = [
            (p.strip(), r.strip()) for p, r in zip(predictions, references)
            if p.strip() and r.strip()
        ]

        if not valid_pairs:
            print("  ⚠ BERTScore: no valid (non-empty) predictions")
            return {
                'bertscore_precision': 0.0,
                'bertscore_recall': 0.0,
                'bertscore_f1': 0.0,
            }

        valid_preds, valid_refs = zip(*valid_pairs)

        # Truncate long strings
        max_chars = 1500
        valid_preds = [p[:max_chars] for p in valid_preds]
        valid_refs = [r[:max_chars] for r in valid_refs]

        skipped = len(predictions) - len(valid_preds)
        if skipped > 0:
            print(f"  ⚠ BERTScore: skipped {skipped} empty predictions")

        P, R, F1 = score(
            list(valid_preds),
            list(valid_refs),
            lang="en",
            model_type="roberta-large",
            verbose=False,
            use_fast_tokenizer=False,
        )

        return {
            'bertscore_precision': P.mean().item(),
            'bertscore_recall': R.mean().item(),
            'bertscore_f1': F1.mean().item(),
        }

    except ImportError:
        print("Warning: bert-score not installed. Run: pip install bert-score")
        return {
            'bertscore_precision': 0.0,
            'bertscore_recall': 0.0,
            'bertscore_f1': 0.0,
        }

    except Exception as e:
        print(f"  ⚠ BERTScore failed: {e}")
        return {
            'bertscore_precision': 0.0,
            'bertscore_recall': 0.0,
            'bertscore_f1': 0.0,
        }

def compute_exact_match(predictions, references):
    """Exact match accuracy (case-insensitive)."""
    correct = sum(
        1 for p, r in zip(predictions, references)
        if p.strip().lower() == r.strip().lower()
    )
    return correct / max(len(predictions), 1)


def compute_token_f1(predictions, references):
    """Token-level F1 score."""
    f1_scores = []
    for pred, ref in zip(predictions, references):
        pt = _normalize_and_tokenize(pred)
        rt = _normalize_and_tokenize(ref)
        if not rt:
            f1_scores.append(1.0 if not pt else 0.0)
            continue
        if not pt:
            f1_scores.append(0.0)
            continue
        common = Counter(pt) & Counter(rt)
        nc = sum(common.values())
        if nc == 0:
            f1_scores.append(0.0)
            continue
        p = nc / len(pt)
        r = nc / len(rt)
        f1 = 2 * p * r / (p + r)
        f1_scores.append(f1)
    
    return np.mean(f1_scores) if f1_scores else 0.0


def compute_bleu(predictions, references, max_n=4):
    """Compute corpus-level BLEU score."""
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        
        refs = [[r.strip().lower().split()] for r in references]
        preds = [p.strip().lower().split() for p in predictions]
        smooth = SmoothingFunction().method1
        
        scores = {}
        for n in range(1, max_n + 1):
            weights = tuple([1.0 / n] * n + [0.0] * (4 - n))
            scores[f'bleu_{n}'] = corpus_bleu(
                refs, preds, weights=weights,
                smoothing_function=smooth
            )
        
        # Standard BLEU-4
        scores['bleu'] = corpus_bleu(
            refs, preds, smoothing_function=smooth
        )
        return scores
    
    except ImportError:
        print("Warning: nltk not available. Using simple BLEU.")
        return _simple_bleu(predictions, references)


def _simple_bleu(predictions, references):
    """Fallback simple BLEU-1 computation."""
    scores = []
    for p, r in zip(predictions, references):
        pt = p.strip().lower().split()
        rt = r.strip().lower().split()
        if not pt or not rt:
            scores.append(0.0)
            continue
        matches = sum(1 for t in pt if t in rt)
        scores.append(matches / len(pt))
    return {'bleu_1': np.mean(scores), 'bleu': np.mean(scores)}


def compute_rouge(predictions, references):
    """Compute ROUGE-1, ROUGE-2, ROUGE-L."""
    try:
        from rouge_score import rouge_scorer
        
        scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
        )
        
        r1, r2, rl = [], [], []
        for p, r in zip(predictions, references):
            s = scorer.score(r.strip(), p.strip())
            r1.append(s['rouge1'].fmeasure)
            r2.append(s['rouge2'].fmeasure)
            rl.append(s['rougeL'].fmeasure)
        
        return {
            'rouge_1': np.mean(r1),
            'rouge_2': np.mean(r2),
            'rouge_l': np.mean(rl),
        }
    
    except ImportError:
        print("Warning: rouge_score not installed. Skipping ROUGE.")
        return {'rouge_1': 0.0, 'rouge_2': 0.0, 'rouge_l': 0.0}


def compute_meteor(predictions, references):
    """Compute METEOR score."""
    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score as ms
        
        # Ensure wordnet is available
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)
        
        scores = []
        for pred, ref in zip(predictions, references):
            pred_tokens = pred.strip().lower().split()
            ref_tokens = ref.strip().lower().split()
            
            if not ref_tokens:
                scores.append(1.0 if not pred_tokens else 0.0)
                continue
            if not pred_tokens:
                scores.append(0.0)
                continue
            
            score = ms([ref_tokens], pred_tokens)
            scores.append(score)
        
        return {'meteor': np.mean(scores)}
    
    except ImportError:
        print("Warning: nltk not available. Skipping METEOR.")
        return {'meteor': 0.0}


def compute_cider(predictions, references):
    """
    Compute CIDEr score (commonly used for image captioning).
    Requires pycocoevalcap or custom implementation.
    """
    try:
        from pycocoevalcap.cider.cider import Cider
        
        # Format for pycocoevalcap: {id: [caption]}
        gts = {i: [r.strip()] for i, r in enumerate(references)}
        res = {i: [p.strip()] for i, p in enumerate(predictions)}
        
        scorer = Cider()
        score, _ = scorer.compute_score(gts, res)
        
        return {'cider': score}
    
    except ImportError:
        # Fallback: simplified TF-IDF based CIDEr approximation
        return _simple_cider(predictions, references)


def _simple_cider(predictions, references):
    """
    Simplified CIDEr approximation using TF-IDF cosine similarity.
    Not exact CIDEr but a reasonable proxy.
    """
    from collections import defaultdict
    import math
    
    def compute_ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    
    def compute_tfidf(text_list, n=4):
        # Document frequency
        df = defaultdict(int)
        docs = []
        for text in text_list:
            tokens = text.strip().lower().split()
            ngrams = set()
            for k in range(1, n + 1):
                ngrams.update(compute_ngrams(tokens, k))
            docs.append(ngrams)
            for ng in ngrams:
                df[ng] += 1
        
        num_docs = len(text_list)
        idf = {ng: math.log(num_docs / (count + 1)) + 1
               for ng, count in df.items()}
        return docs, idf
    
    # Build IDF from references
    _, idf = compute_tfidf(references)
    
    scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.strip().lower().split()
        ref_tokens = ref.strip().lower().split()
        
        if not pred_tokens or not ref_tokens:
            scores.append(0.0)
            continue
        
        # Compute TF for both
        pred_ngrams = Counter()
        ref_ngrams = Counter()
        for n in range(1, 5):
            pred_ngrams.update(compute_ngrams(pred_tokens, n))
            ref_ngrams.update(compute_ngrams(ref_tokens, n))
        
        # Cosine similarity with IDF weighting
        common = set(pred_ngrams.keys()) & set(ref_ngrams.keys())
        if not common:
            scores.append(0.0)
            continue
        
        dot = sum(
            pred_ngrams[ng] * ref_ngrams[ng] * idf.get(ng, 1.0) ** 2
            for ng in common
        )
        norm_pred = math.sqrt(sum(
            (pred_ngrams[ng] * idf.get(ng, 1.0)) ** 2
            for ng in pred_ngrams
        ))
        norm_ref = math.sqrt(sum(
            (ref_ngrams[ng] * idf.get(ng, 1.0)) ** 2
            for ng in ref_ngrams
        ))
        
        if norm_pred > 0 and norm_ref > 0:
            scores.append(dot / (norm_pred * norm_ref))
        else:
            scores.append(0.0)
    
    return {'cider': np.mean(scores) * 10.0}  # Scale to match CIDEr range


# ════════════════════════════════════════════════════════════
# Master metric computation function
# ════════════════════════════════════════════════════════════

def compute_all_metrics(predictions, references, metrics=None):
    """
    Compute all specified evaluation metrics.
    
    Args:
        predictions : List[str] of generated texts
        references  : List[str] of ground-truth texts
        metrics     : List of metric names to compute
                      Options: 'bleu', 'rouge', 'meteor', 'cider',
                               'exact_match', 'f1_token'
    
    Returns:
        Dictionary of metric_name → score
    """
    if metrics is None:
        metrics = ['bleu', 'rouge', 'exact_match', 'f1_token', 'bertscore']

    results = {}
    
    if 'exact_match' in metrics:
        results['exact_match'] = compute_exact_match(
            predictions, references
        )
    
    if 'f1_token' in metrics:
        results['f1_token'] = compute_token_f1(
            predictions, references
        )
    
    if 'bleu' in metrics:
        bleu_scores = compute_bleu(predictions, references)
        results.update(bleu_scores)
    
    if 'rouge' in metrics:
        rouge_scores = compute_rouge(predictions, references)
        results.update(rouge_scores)
    
    if 'meteor' in metrics:
        meteor_scores = compute_meteor(predictions, references)
        results.update(meteor_scores)
    
    if 'cider' in metrics:
        cider_scores = compute_cider(predictions, references)
        results.update(cider_scores)
    
    if 'bertscore' in metrics:
        bertscore_results = compute_bertscore(predictions, references)
        results.update(bertscore_results)

    return results


# ════════════════════════════════════════════════════════════
# Text normalization utilities
# ════════════════════════════════════════════════════════════

def _normalize_and_tokenize(text):
    """Normalize and tokenize text for F1 computation."""
    text = text.strip().lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    # Remove common stop words
    stop_words = {
        'a', 'an', 'the', 'is', 'are', 'was', 'were',
        'of', 'in', 'to', 'for', 'on', 'at', 'by',
        'and', 'or', 'but', 'with', 'this', 'that',
        'it', 'its', 'as', 'be', 'been', 'being',
    }
    tokens = [t for t in tokens if t not in stop_words]
    return tokens


def normalize_medical_text(text):
    """
    Normalize medical text for better comparison.
    Handles common medical abbreviations and variations.
    """
    text = text.strip().lower()
    
    # Common medical normalizations
    replacements = {
        'x-ray': 'xray',
        'x ray': 'xray',
        'ct scan': 'ct',
        'ct-scan': 'ct',
        'mri scan': 'mri',
        'mri-scan': 'mri',
        'left-sided': 'left',
        'right-sided': 'right',
        'bilateral': 'both sides',
        'anteroposterior': 'ap',
        'posteroanterior': 'pa',
        'a-p': 'ap',
        'p-a': 'pa',
    }
    
    for old, new in replacements.items():
        text = text.replace(old, new)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


# ════════════════════════════════════════════════════════════
# Display utilities
# ════════════════════════════════════════════════════════════

def print_generation_samples(predictions, references, n=10):
    """Print sample generations for qualitative evaluation."""
    print(f"\n{'─' * 60}")
    print(f"SAMPLE GENERATIONS "
          f"({min(n, len(predictions))} of {len(predictions)} examples)")
    print(f"{'─' * 60}")
    
    for i in range(min(n, len(predictions))):
        pred_norm = predictions[i].strip().lower()
        ref_norm = references[i].strip().lower()
        match = '✓' if pred_norm == ref_norm else '✗'
        
        # Compute per-sample token F1
        sample_f1 = compute_token_f1(
            [predictions[i]], [references[i]]
        )
        
        print(f"\n  [{i + 1}] {match}  (F1: {sample_f1:.3f})")
        print(f"    Reference  : {references[i]}")
        print(f"    Prediction : {predictions[i]}")
    
    print(f"{'─' * 60}\n")


def print_metrics_summary(metrics, title="EVALUATION METRICS"):
    """Print formatted metrics summary."""
    print(f"\n{'═' * 50}")
    print(f"  {title}")
    print(f"{'═' * 50}")
    
    # Group metrics by category
    categories = {
        'Accuracy': ['exact_match'],
        'Token Overlap': ['f1_token'],
        'BLEU': ['bleu', 'bleu_1', 'bleu_2', 'bleu_3', 'bleu_4'],
        'ROUGE': ['rouge_1', 'rouge_2', 'rouge_l'],
        'Other': ['meteor', 'cider'],
        'Loss': ['val_loss', 'train_loss'],
    }
    
    for category, metric_names in categories.items():
        cat_metrics = {
            k: v for k, v in metrics.items() if k in metric_names
        }
        if cat_metrics:
            print(f"\n  {category}:")
            for name, value in cat_metrics.items():
                if isinstance(value, float):
                    print(f"    {name:20s}: {value:.4f}")
                else:
                    print(f"    {name:20s}: {value}")
    
    # Print any remaining metrics not in categories
    all_categorized = set()
    for names in categories.values():
        all_categorized.update(names)
    
    remaining = {
        k: v for k, v in metrics.items()
        if k not in all_categorized
    }
    if remaining:
        print(f"\n  Other:")
        for name, value in remaining.items():
            if isinstance(value, float):
                print(f"    {name:20s}: {value:.4f}")
            else:
                print(f"    {name:20s}: {value}")
    
    print(f"{'═' * 50}\n")


def save_predictions(predictions, references, save_path,
                     additional_info=None):
    """
    Save predictions and references to a file for later analysis.
    
    Args:
        predictions     : List[str]
        references      : List[str]
        save_path       : Output file path
        additional_info : Optional dict of extra info per sample
    """
    import csv
    
    save_path = str(save_path)
    
    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Header
        header = ['index', 'reference', 'prediction', 'exact_match',
                  'token_f1']
        if additional_info:
            header.extend(additional_info.keys())
        writer.writerow(header)
        
        # Rows
        for i, (pred, ref) in enumerate(zip(predictions, references)):
            em = 1 if pred.strip().lower() == ref.strip().lower() else 0
            f1 = compute_token_f1([pred], [ref])
            
            row = [i, ref, pred, em, f'{f1:.4f}']
            
            if additional_info:
                for key in additional_info:
                    val = additional_info[key]
                    if isinstance(val, list) and i < len(val):
                        row.append(val[i])
                    else:
                        row.append('')
            
            writer.writerow(row)
    
    print(f"  Predictions saved to: {save_path}")
    print(f"  Total samples: {len(predictions)}")


# ════════════════════════════════════════════════════════════
# Error analysis utilities
# ════════════════════════════════════════════════════════════

def analyze_errors(predictions, references, top_n=20):
    """
    Analyze common error patterns in predictions.
    
    Returns:
        Dictionary with error analysis results
    """
    analysis = {
        'total_samples': len(predictions),
        'exact_matches': 0,
        'partial_matches': 0,
        'no_matches': 0,
        'avg_pred_length': 0,
        'avg_ref_length': 0,
        'length_mismatch': [],
        'common_errors': Counter(),
    }
    
    pred_lengths = []
    ref_lengths = []
    
    for pred, ref in zip(predictions, references):
        pred_clean = pred.strip().lower()
        ref_clean = ref.strip().lower()
        
        pred_lengths.append(len(pred_clean.split()))
        ref_lengths.append(len(ref_clean.split()))
        
        if pred_clean == ref_clean:
            analysis['exact_matches'] += 1
        elif compute_token_f1([pred], [ref]) > 0.5:
            analysis['partial_matches'] += 1
        else:
            analysis['no_matches'] += 1
            # Track error patterns
            analysis['common_errors'][(ref_clean, pred_clean)] += 1
    
    analysis['avg_pred_length'] = np.mean(pred_lengths)
    analysis['avg_ref_length'] = np.mean(ref_lengths)
    analysis['exact_match_rate'] = (
        analysis['exact_matches'] / max(len(predictions), 1)
    )
    
    # Print analysis
    print(f"\n{'═' * 50}")
    print("ERROR ANALYSIS")
    print(f"{'═' * 50}")
    print(f"  Total samples     : {analysis['total_samples']}")
    print(f"  Exact matches     : {analysis['exact_matches']} "
          f"({analysis['exact_match_rate']*100:.1f}%)")
    print(f"  Partial matches   : {analysis['partial_matches']} "
          f"({analysis['partial_matches']/max(len(predictions),1)*100:.1f}%)")
    print(f"  No matches        : {analysis['no_matches']} "
          f"({analysis['no_matches']/max(len(predictions),1)*100:.1f}%)")
    print(f"  Avg pred length   : {analysis['avg_pred_length']:.1f} words")
    print(f"  Avg ref length    : {analysis['avg_ref_length']:.1f} words")
    
    # Show most common errors
    if analysis['common_errors']:
        print(f"\n  Top {min(top_n, len(analysis['common_errors']))} "
              f"error patterns:")
        for (ref, pred), count in analysis['common_errors'].most_common(top_n):
            ref_short = ref[:40] + '...' if len(ref) > 40 else ref
            pred_short = pred[:40] + '...' if len(pred) > 40 else pred
            print(f"    [{count}x] ref='{ref_short}' → pred='{pred_short}'")
    
    print(f"{'═' * 50}\n")
    
    return analysis