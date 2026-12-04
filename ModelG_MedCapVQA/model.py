import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
import math


class AttentionPooling(nn.Module):
    """Attention-based pooling layer"""
    def __init__(self, hidden_size):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1, bias=False)
        )

    def forward(self, x, mask=None):
        # x: (batch_size, seq_len, hidden_size)
        attention_weights = self.attention(x)  # (batch_size, seq_len, 1)

        if mask is not None:
            attention_weights = attention_weights.masked_fill(
                mask.unsqueeze(-1) == 0, -1e9
            )

        attention_weights = F.softmax(attention_weights, dim=1)
        pooled = torch.sum(x * attention_weights, dim=1)

        return pooled, attention_weights.squeeze(-1)


class TextEncoder(nn.Module):
    """
    Transformer encoder for text processing.
    Takes its own per-encoder parameters and returns both the sequence-level
    and the pooled representation.
    """
    def __init__(self, input_size, hidden_size, num_layers, num_heads,
                 dropout, pooling_type='attention'):
        super(TextEncoder, self).__init__()

        # Projection from BERT dim -> encoder hidden dim
        self.projection = nn.Linear(input_size, hidden_size)

        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)

        # Pooling
        if pooling_type == 'attention':
            self.pooling = AttentionPooling(hidden_size)
        else:
            self.pooling = None

    def forward(self, x, attention_mask=None):
        x = self.projection(x)
        x = self.layer_norm(x)

        if attention_mask is not None:
            src_key_padding_mask = ~attention_mask.bool()
        else:
            src_key_padding_mask = None

        encoded = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        if self.pooling is not None:
            pooled, attention_weights = self.pooling(encoded, attention_mask)
        else:
            if attention_mask is not None:
                mask_float = attention_mask.unsqueeze(-1).float()
                pooled = (encoded * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1e-9)
            else:
                pooled = encoded.mean(dim=1)
            attention_weights = None

        # Return the sequence and the pooled representation
        # so cross-attention can operate on transformer output, not raw projection
        return encoded, pooled, attention_weights


class MedCaptionVQANet(nn.Module):
    def __init__(self, hp):
        super(MedCaptionVQANet, self).__init__()
        self.hp = hp

        # Validate hidden size consistency for cross-attention compatibility
        assert hp['caption_encoder_hidden'] == hp['fusion_hidden_size'], \
            f"caption_encoder_hidden ({hp['caption_encoder_hidden']}) must match fusion_hidden_size ({hp['fusion_hidden_size']})"
        assert hp['question_encoder_hidden'] == hp['fusion_hidden_size'], \
            f"question_encoder_hidden ({hp['question_encoder_hidden']}) must match fusion_hidden_size ({hp['fusion_hidden_size']})"

        # Initialize BERT for text encoding
        self.bert_model = AutoModel.from_pretrained(hp['bert_model'])

        # BERT freezing strategy
        self._setup_bert_freezing()

        # Text encoders use their own config parameters
        self.caption_encoder = TextEncoder(
            input_size=hp['text_input_size'],
            hidden_size=hp['caption_encoder_hidden'],
            num_layers=hp['caption_encoder_layers'],
            num_heads=hp['caption_encoder_heads'],
            dropout=hp['caption_encoder_dropout'],
            pooling_type=hp.get('caption_pooling', 'attention')
        )
        self.question_encoder = TextEncoder(
            input_size=hp['text_input_size'],
            hidden_size=hp['question_encoder_hidden'],
            num_layers=hp['question_encoder_layers'],
            num_heads=hp['question_encoder_heads'],
            dropout=hp['question_encoder_dropout'],
            pooling_type=hp.get('question_pooling', 'attention')
        )

        # Cross-attention between caption and question
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hp['fusion_hidden_size'],
            num_heads=hp['fusion_heads'],
            dropout=hp['fusion_dropout'],
            batch_first=True
        )

        # Self-attention for enhanced representations
        self.caption_self_attention = nn.MultiheadAttention(
            embed_dim=hp['fusion_hidden_size'],
            num_heads=hp['fusion_heads'],
            dropout=hp['fusion_dropout'],
            batch_first=True
        )

        self.question_self_attention = nn.MultiheadAttention(
            embed_dim=hp['fusion_hidden_size'],
            num_heads=hp['fusion_heads'],
            dropout=hp['fusion_dropout'],
            batch_first=True
        )

        # Layer normalization
        self.ln_caption = nn.LayerNorm(hp['fusion_hidden_size'])
        self.ln_question = nn.LayerNorm(hp['fusion_hidden_size'])
        self.ln_fusion = nn.LayerNorm(hp['fusion_hidden_size'] * 2)

        # Classification head
        classifier_layers = []
        input_size = hp['fusion_hidden_size'] * 2

        for i, hidden_size in enumerate(hp['classifier_hidden_sizes']):
            classifier_layers.extend([
                nn.Linear(input_size, hidden_size),
                nn.GELU(),
                nn.LayerNorm(hidden_size),
                nn.Dropout(hp['classifier_dropout'])
            ])
            input_size = hidden_size

        classifier_layers.append(nn.Linear(input_size, hp['n_classes']))

        self.classifier = nn.Sequential(*classifier_layers)

        # The model returns raw logits.
        # Binary: use BCEWithLogitsLoss (applies sigmoid internally)
        # Multiclass: use CrossEntropyLoss (applies softmax internally)

        # Initialize weights (skip BERT - already pretrained)
        self._initialize_weights()

        # Print parameter breakdown
        self._print_param_breakdown()

    def _setup_bert_freezing(self):
        """
        Partial BERT freezing: freeze embedding + first N layers,
        fine-tune the top layers.
        """
        if self.hp.get('freeze_bert', False):
            for param in self.bert_model.parameters():
                param.requires_grad = False
            print("BERT: Fully frozen")
        else:
            freeze_layers = self.hp.get('bert_freeze_layers', 6)

            # Freeze embeddings
            for param in self.bert_model.embeddings.parameters():
                param.requires_grad = False

            # Freeze first N encoder layers
            for i in range(freeze_layers):
                for param in self.bert_model.encoder.layer[i].parameters():
                    param.requires_grad = False

            total_layers = len(self.bert_model.encoder.layer)
            trainable_layers = total_layers - freeze_layers

            print(f"BERT: Embeddings frozen, layers 0-{freeze_layers-1} frozen, "
                  f"layers {freeze_layers}-{total_layers-1} trainable "
                  f"({trainable_layers} layers fine-tuned)")

    def unfreeze_bert_fully(self):
        """Unfreeze all BERT parameters (called after warmup epochs)"""
        for param in self.bert_model.parameters():
            param.requires_grad = True
        print("BERT: All layers unfrozen for fine-tuning")

    def _print_param_breakdown(self):
        """Print parameter breakdown by component"""
        bert_total = sum(p.numel() for p in self.bert_model.parameters())
        bert_trainable = sum(p.numel() for p in self.bert_model.parameters() if p.requires_grad)
        head_total = sum(p.numel() for p in self.parameters()) - bert_total
        head_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad) - bert_trainable

        print(f"\nParameter Breakdown:")
        print(f"  BERT       : {bert_total:>12,} total | {bert_trainable:>12,} trainable")
        print(f"  Head/Fusion: {head_total:>12,} total | {head_trainable:>12,} trainable")
        print(f"  Total      : {bert_total + head_total:>12,} total | "
              f"{bert_trainable + head_trainable:>12,} trainable")

    def _initialize_weights(self):
        """Initialize non-BERT model weights"""
        for name, module in self.named_modules():
            if 'bert_model' in name:
                continue
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)

    def encode_text(self, text_input):
        """
        Encode text using BERT.
        Gradients are controlled by param.requires_grad (no torch.no_grad()).
        """
        outputs = self.bert_model(**text_input)
        encoded_text = outputs.last_hidden_state
        attention_mask = text_input['attention_mask']
        return encoded_text, attention_mask

    def forward(self, caption_input, question_input):
        """
        Args:
            caption_input: Dict with 'input_ids' and 'attention_mask'
            question_input: Dict with 'input_ids' and 'attention_mask'
        Returns:
            logits: Raw logits (no sigmoid/softmax applied)
        """
        # Encode texts with BERT
        caption_encoded, caption_mask = self.encode_text(caption_input)
        question_encoded, question_mask = self.encode_text(question_input)

        # Apply text encoders
        # TextEncoder returns (sequence, pooled, attention_weights)
        # We use the sequence output (post-transformer) for cross/self attention
        caption_seq, caption_repr, caption_attention = self.caption_encoder(
            caption_encoded, caption_mask
        )
        question_seq, question_repr, question_attention = self.question_encoder(
            question_encoded, question_mask
        )

        # Self-attention with padding masks
        caption_key_padding_mask = ~caption_mask.bool() if caption_mask is not None else None
        question_key_padding_mask = ~question_mask.bool() if question_mask is not None else None

        caption_self_att, _ = self.caption_self_attention(
            caption_seq, caption_seq, caption_seq,
            key_padding_mask=caption_key_padding_mask
        )
        question_self_att, _ = self.question_self_attention(
            question_seq, question_seq, question_seq,
            key_padding_mask=question_key_padding_mask
        )

        # Residual connections
        caption_seq = caption_seq + caption_self_att
        question_seq = question_seq + question_self_att

        # Cross-attention: Question attends to Caption
        attended_question, cross_attention = self.cross_attention(
            query=question_seq,
            key=caption_seq,
            value=caption_seq,
            key_padding_mask=caption_key_padding_mask
        )

        # Pool attended representations
        if question_mask is not None:
            mask_float = question_mask.unsqueeze(-1).float()
            attended_question_pooled = (
                (attended_question * mask_float).sum(dim=1) /
                mask_float.sum(dim=1).clamp(min=1e-9)
            )
        else:
            attended_question_pooled = attended_question.mean(dim=1)

        # Layer normalization
        caption_repr = self.ln_caption(caption_repr)
        attended_question_pooled = self.ln_question(attended_question_pooled)

        # Fusion
        fused_features = torch.cat(
            [caption_repr, attended_question_pooled], dim=-1
        )
        fused_features = self.ln_fusion(fused_features)

        # Classification - raw logits only
        logits = self.classifier(fused_features)

        return logits


# ================================================================
# Loss functions
# ================================================================
class BinaryCrossEntropyLoss(nn.Module):
    """
    Uses BCEWithLogitsLoss, which applies the sigmoid internally; the model
    returns raw logits.
    """
    def __init__(self, pos_weight=None):
        super(BinaryCrossEntropyLoss, self).__init__()
        if pos_weight is not None:
            self.bce_loss = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor(pos_weight)
            )
        else:
            self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, prediction, target):
        prediction = prediction.view(-1)
        target = target.view(-1).float()
        return self.bce_loss(prediction, target)


class CrossEntropyLoss(nn.Module):
    def __init__(self, class_weights=None, label_smoothing=0.0):
        super(CrossEntropyLoss, self).__init__()
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=label_smoothing
        )

    def forward(self, prediction, target):
        if target.dim() > 1:
            target = target.squeeze()
        return self.ce_loss(prediction, target.long())


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, prediction, target):
        ce_loss = F.cross_entropy(prediction, target.long(), reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss