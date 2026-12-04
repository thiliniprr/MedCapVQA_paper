import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, ViTConfig
import math


class MedVQANet(nn.Module):
    def __init__(self, hp):
        super(MedVQANet, self).__init__()
        self.hp = hp

        # -----------------------
        # Vision Processing
        # -----------------------
        if hp.get('use_pretrained_vit', False) and hp.get('use_raw_images', False):
            self.vit_model = ViTModel.from_pretrained(hp['vit_model_name'])
            self.image_feat_dim = self.vit_model.config.hidden_size
            print(f"Using pretrained ViT: {hp['vit_model_name']}")
        else:
            self.vit_model = None
            self.image_feat_dim = hp['image_input_size']
            print(f"Using precomputed features with dimension: {self.image_feat_dim}")

        # -----------------------
        # Text LSTM Processing
        # -----------------------
        self.text_lstm = nn.LSTM(
            input_size=hp['text_input_size'],
            hidden_size=hp['text_lstm_hidden_size'],
            num_layers=hp['text_lstm_n_layers'],
            batch_first=True,
            dropout=hp['text_lstm_dropout'] if hp['text_lstm_n_layers'] > 1 else 0,
            bidirectional=hp['text_bidirectional']
        )

        self.text_feat_dim = hp['text_lstm_hidden_size'] * (2 if hp['text_bidirectional'] else 1)

        # -----------------------
        # Feature Projection Layers
        # -----------------------
        self.image_proj = nn.Sequential(
            nn.Linear(self.image_feat_dim, hp['cross_attention_dim']),
            nn.ReLU(),
            nn.Dropout(hp.get('projection_dropout', 0.1))
        )

        self.text_proj = nn.Sequential(
            nn.Linear(self.text_feat_dim, hp['cross_attention_dim']),
            nn.ReLU(),
            nn.Dropout(hp.get('projection_dropout', 0.1))
        )

        # -----------------------
        # Cross-Modal Attention
        # -----------------------
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hp['cross_attention_dim'],
            num_heads=hp['cross_attention_heads'],
            dropout=hp['cross_attention_dropout'],
            batch_first=True
        )

        # Self-attention for both modalities
        self.image_self_attention = nn.MultiheadAttention(
            embed_dim=hp['cross_attention_dim'],
            num_heads=hp['cross_attention_heads'],
            dropout=hp['cross_attention_dropout'],
            batch_first=True
        )

        self.text_self_attention = nn.MultiheadAttention(
            embed_dim=hp['cross_attention_dim'],
            num_heads=hp['cross_attention_heads'],
            dropout=hp['cross_attention_dropout'],
            batch_first=True
        )

        # -----------------------
        # Layer Normalization
        # -----------------------
        self.ln_image = nn.LayerNorm(hp['cross_attention_dim'])
        self.ln_text = nn.LayerNorm(hp['cross_attention_dim'])
        self.ln_fusion = nn.LayerNorm(hp['cross_attention_dim'] * 2)

        # -----------------------
        # Classification Head
        # -----------------------
        fusion_dim = hp['cross_attention_dim'] * 2

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hp['n_dense1_units']),
            nn.ReLU(),
            nn.LayerNorm(hp['n_dense1_units']),
            nn.Dropout(hp['classifier_dropout']),

            nn.Linear(hp['n_dense1_units'], hp['n_dense2_units']),
            nn.ReLU(),
            nn.LayerNorm(hp['n_dense2_units']),
            nn.Dropout(hp['classifier_dropout']),

            nn.Linear(hp['n_dense2_units'], hp['n_classes'])
        )

        self.sigmoid = nn.Sigmoid()

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        param.data.fill_(0)

    def forward(self, image_feat_in, text_feat_in):
        """
        Args:
            image_feat_in: (B, N, D) for precomputed features or (B, 3, H, W) for raw images
            text_feat_in: (B, L, 768) BioBERT embeddings (fixed length from tokenizer)
        """
        batch_size = image_feat_in.shape[0]

        # -----------------------
        # Image Processing
        # -----------------------
        if self.vit_model is not None:
            # Process raw images with ViT
            if len(image_feat_in.shape) == 4:  # Raw images (B, 3, H, W)
                vit_outputs = self.vit_model(pixel_values=image_feat_in)
                image_features = vit_outputs.last_hidden_state  # (B, N+1, D)
                image_patches = image_features[:, 1:, :]  # Remove CLS token
            else:
                raise ValueError("Expected 4D tensor for raw images when using ViT")
        else:
            # Handle precomputed features
            if len(image_feat_in.shape) == 2:
                # (B, D) -> (B, 1, D)
                image_patches = image_feat_in.unsqueeze(1)
            elif len(image_feat_in.shape) == 3:
                # (B, N, D) - already correct
                image_patches = image_feat_in
            else:
                raise ValueError(f"Unexpected image feature shape: {image_feat_in.shape}")

        # -----------------------
        # Text Processing
        # -----------------------
        # text_feat_in is now [B, L, 768] (fixed length, no extra dims)
        if text_feat_in.dim() == 4:
            text_feat_in = text_feat_in.squeeze(1)

        text_features, _ = self.text_lstm(text_feat_in)  # (B, L, text_feat_dim)

        # -----------------------
        # Project to Common Space
        # -----------------------
        image_proj = self.image_proj(image_patches)  # (B, N, cross_attention_dim)
        text_proj = self.text_proj(text_features)     # (B, L, cross_attention_dim)

        # Apply layer normalization
        image_proj = self.ln_image(image_proj)
        text_proj = self.ln_text(text_proj)

        # -----------------------
        # Self-Attention
        # -----------------------
        image_self_att, _ = self.image_self_attention(
            query=image_proj, key=image_proj, value=image_proj
        )
        text_self_att, _ = self.text_self_attention(
            query=text_proj, key=text_proj, value=text_proj
        )

        # Residual connections
        image_proj = image_proj + image_self_att
        text_proj = text_proj + text_self_att

        # -----------------------
        # Cross-Modal Attention
        # -----------------------
        # Text queries Image
        attended_text, _ = self.cross_attention(
            query=text_proj,
            key=image_proj,
            value=image_proj
        )

        # Image queries Text
        attended_image, _ = self.cross_attention(
            query=image_proj,
            key=text_proj,
            value=text_proj
        )

        # -----------------------
        # Feature Pooling
        # -----------------------
        text_representation = attended_text.mean(dim=1)    # (B, cross_attention_dim)
        image_representation = attended_image.mean(dim=1)  # (B, cross_attention_dim)

        # -----------------------
        # Fusion and Classification
        # -----------------------
        fused_features = torch.cat([text_representation, image_representation], dim=-1)
        fused_features = self.ln_fusion(fused_features)

        logits = self.classifier(fused_features)

        if self.hp['n_classes'] == 1:
            logits = self.sigmoid(logits)

        return logits


class BinaryCrossEntropyLoss(nn.Module):
    def __init__(self, pos_weight=None):
        super(BinaryCrossEntropyLoss, self).__init__()
        self.bce_loss = nn.BCELoss()
        if pos_weight is not None:
            self.bce_with_logits = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        else:
            self.bce_with_logits = None

    def forward(self, prediction, target):
        prediction = prediction.view(-1)
        target = target.view(-1)

        if self.bce_with_logits is not None:
            loss = self.bce_with_logits(prediction, target)
        else:
            loss = self.bce_loss(prediction, target)
        return loss


class CrossEntropyLoss(nn.Module):
    def __init__(self, class_weights=None, label_smoothing=0.0):
        super(CrossEntropyLoss, self).__init__()
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    def forward(self, prediction, target):
        if target.dim() > 1:
            target = target.squeeze()
        loss = self.ce_loss(prediction, target.long())
        return loss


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