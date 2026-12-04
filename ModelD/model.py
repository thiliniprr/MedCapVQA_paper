import torch
import torch.nn as nn
import torch.nn.functional as F


class MedVQANet(nn.Module):
    def __init__(self, hp):
        super(MedVQANet, self).__init__()
        self.hp = hp

        # -----------------------
        # Image LSTM (same)
        # -----------------------
        self.image_lstm = nn.LSTM(
            input_size=hp['image_input_size'],
            hidden_size=hp['image_lstm_hidden_size'],
            num_layers=hp['image_lstm_n_layers'],
            batch_first=True,
            dropout=hp['image_lstm_dropout'],
            bidirectional=hp['image_bidirectional']
        )

        # -----------------------
        # Text LSTM (same)
        # -----------------------
        self.text_lstm = nn.LSTM(
            input_size=hp['text_input_size'],
            hidden_size=hp['text_lstm_hidden_size'],
            num_layers=hp['text_lstm_n_layers'],
            batch_first=True,
            dropout=hp['text_lstm_dropout'],
            bidirectional=hp['text_bidirectional']
        )

        # -----------------------
        # Feature dimensions (same)
        # -----------------------
        self.image_feat_dim = hp['image_lstm_hidden_size'] * (2 if hp['image_bidirectional'] else 1)
        self.text_feat_dim = hp['text_lstm_hidden_size'] * (2 if hp['text_bidirectional'] else 1)

        # -----------------------
        # Project image to same dim as text (same)
        # -----------------------
        self.image_proj = nn.Linear(self.image_feat_dim, self.text_feat_dim)

        # -----------------------
        # Self attention
        # Both image and text attend to each other jointly
        # -----------------------
        self.self_attention = nn.MultiheadAttention(
            embed_dim=self.text_feat_dim,
            num_heads=8,
            batch_first=True
        )

        # -----------------------
        # Classification Head
        # Now uses single pooled representation from self-attention
        # -----------------------
        fusion_dim = self.text_feat_dim  # single pooled output instead of concat

        self.dense_layer1 = nn.Linear(fusion_dim, hp['n_dense1_units'])
        self.dense_layer2 = nn.Linear(hp['n_dense1_units'], hp['n_dense2_units'])
        self.classification_layer = nn.Linear(hp['n_dense2_units'], hp['n_classes'])

        self.sigmoid = nn.Sigmoid()

    def forward(self, image_feat_in, text_feat_in):
        """
        image_feat_in: (B, 512) or (B, T_img, 512)
        text_feat_in : (B, T_txt, 768)
        """

        # -----------------------
        # Handle dims (same)
        # -----------------------
        if image_feat_in.dim() == 2:
            image_feat_in = image_feat_in.unsqueeze(1)
        if text_feat_in.dim() == 2:
            text_feat_in = text_feat_in.unsqueeze(1)

        # -----------------------
        # Encode image & text (same)
        # -----------------------
        image_feats, _ = self.image_lstm(image_feat_in)   # (B, T_img, D_img)
        text_feats, _ = self.text_lstm(text_feat_in)      # (B, T_txt, D_txt)

        # -----------------------
        # Project image features (same)
        # -----------------------
        image_feats_proj = self.image_proj(image_feats)   # (B, T_img, D_txt)

        # -----------------------
        # Concatenate into single sequence
        # -----------------------
        # [B, T_img + T_txt, D_txt]
        combined = torch.cat([image_feats_proj, text_feats], dim=1)

        # -----------------------
        # Self Attention
        # Query = Key = Value = combined sequence
        # -----------------------
        attended, _ = self.self_attention(
            query=combined,
            key=combined,
            value=combined
        )  # (B, T_img + T_txt, D_txt)

        # -----------------------
        # Mean pool over entire attended sequence
        # -----------------------
        pooled = attended.mean(dim=1)  # (B, D_txt)

        # -----------------------
        # Classification (same)
        # -----------------------
        x = F.relu(self.dense_layer1(pooled))
        x = F.relu(self.dense_layer2(x))
        logits = self.classification_layer(x)

        if self.hp['n_classes'] == 1:
            logits = self.sigmoid(logits)

        return logits


class BinaryCrossEntropyLoss(nn.Module):
    def __init__(self):
        super(BinaryCrossEntropyLoss, self).__init__()
        self.bce_loss = nn.BCELoss()

    def forward(self, prediction, target):
        prediction = torch.reshape(prediction, [-1])
        target = torch.reshape(target, [-1])
        loss = self.bce_loss(prediction, target)
        return loss


class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super(CrossEntropyLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, prediction, target):
        loss = self.ce_loss(prediction, target)
        return loss