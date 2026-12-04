import torch.nn as nn
import torch
import torch.nn.functional as F


class MedVQANet(nn.Module):
    def __init__(self, hp):
        super(MedVQANet, self).__init__()
        self.hp = hp
        self.image_lstm = nn.LSTM(
            input_size=hp['image_input_size'],
            hidden_size=hp['image_lstm_hidden_size'],
            num_layers=hp['image_lstm_n_layers'],
            batch_first=True,
            dropout=hp['image_lstm_dropout'],
            bidirectional=hp['image_bidirectional']
        )

        self.text_lstm = nn.LSTM(
            input_size=hp['text_input_size'],
            hidden_size=hp['text_lstm_hidden_size'],
            num_layers=hp['text_lstm_n_layers'],
            batch_first=True,
            dropout=hp['text_lstm_dropout'],
            bidirectional=hp['text_bidirectional']
        )

        self.dense_layer1 = nn.Linear(in_features=hp['dense1_input'], out_features=hp['n_dense1_units'])
        self.dense_layer2 = nn.Linear(in_features=hp['n_dense1_units'], out_features=hp['n_dense2_units'])
        self.classification_layer = nn.Linear(in_features=hp['n_dense2_units'], out_features=hp['n_classes'])
        self.sigmoid = nn.Sigmoid()

    def forward(self, image_feat_in, text_feat_in):
        """
        Args:
            image_feat_in: [batch, feat_dim] or [batch, img_seq_len, feat_dim]
            text_feat_in:  [batch, text_seq_len, 768]
        Returns:
            logits: [batch, n_classes] or [batch, 1]
        """
        # If image features are 2D [batch, feat_dim], add a seq_len dim -> [batch, 1, feat_dim]
        if image_feat_in.dim() == 2:
            image_feat_in = image_feat_in.unsqueeze(1)

        # Image LSTM: [batch, seq_len, feat_dim] -> [batch, seq_len, num_directions * hidden]
        image_feat_out, _ = self.image_lstm(image_feat_in)
        # Take last time step: [batch, num_directions * hidden]
        image_feat_out = image_feat_out[:, -1, :]

        # If text features somehow end up 2D, add seq_len dim
        if text_feat_in.dim() == 2:
            text_feat_in = text_feat_in.unsqueeze(1)

        # Text LSTM: [batch, text_seq_len, 768] -> [batch, text_seq_len, num_directions * hidden]
        text_feat_out, _ = self.text_lstm(text_feat_in)
        # Take last time step: [batch, num_directions * hidden]
        text_feat_out = text_feat_out[:, -1, :]

        # Concatenate: [batch, dense1_input]
        merge_feat = torch.cat([image_feat_out, text_feat_out], dim=-1)

        dense_out = F.relu(self.dense_layer1(merge_feat))
        dense_out = F.relu(self.dense_layer2(dense_out))

        if self.hp['n_classes'] == 1:
            logits = self.sigmoid(self.classification_layer(dense_out))
        else:
            logits = self.classification_layer(dense_out)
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