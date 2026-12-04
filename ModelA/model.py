import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class AquaNet(nn.Module):
    """AquaNet. V2 change: works on batches (the original handled one question at a time).
    - image: a 512-d vector per image is one LSTM time step, (B, 512) -> (B, 1, 512); the original
      ran the LSTM over the batch dimension, which is only correct for batch size 1
    - question: zero-padded word-vector sequences (data_generator.collate_fn); the LSTM output at the
      last real word is used (packed sequences), as the original used the last step of an unpadded
      sequence
    With batch size 1 both give the same result as the original."""

    def __init__(self, hp):
        super(AquaNet, self).__init__()
        self.hp = hp
        self.image_lstm = nn.LSTM(input_size=hp['image_input_size'], hidden_size=hp['image_lstm_hidden_size'],
                                  num_layers=hp['image_lstm_n_layers'], batch_first=True,
                                  dropout=hp['image_lstm_dropout'], bidirectional=hp['image_bidirectional'])
        self.text_lstm = nn.LSTM(input_size=hp['text_input_size'], hidden_size=hp['text_lstm_hidden_size'],
                                 num_layers=hp['text_lstm_n_layers'], batch_first=True,
                                 dropout=hp['text_lstm_dropout'], bidirectional=hp['text_bidirectional'])
        self.dense_layer1 = nn.Linear(in_features=hp['dense1_input'], out_features=hp['n_dense1_units'])
        self.dense_layer2 = nn.Linear(in_features=hp['n_dense1_units'], out_features=hp['n_dense2_units'])
        self.classification_layer = nn.Linear(in_features=hp['n_dense2_units'], out_features=hp['n_classes'])
        self.sigmoid = nn.Sigmoid()

    def forward(self, image_feat_in, text_feat_in):
        if image_feat_in.dim() == 2:                       # (B, 512) -> (B, 1, 512)
            image_feat_in = image_feat_in.unsqueeze(1)
        image_feat_out, _ = self.image_lstm(image_feat_in)
        image_feat_out = image_feat_out[:, -1]

        if text_feat_in.dim() == 4:                        # (B, 1, L, 300) from older loaders
            text_feat_in = text_feat_in.squeeze(1)
        lengths = (text_feat_in.abs().sum(-1) > 0).sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(text_feat_in, lengths, batch_first=True, enforce_sorted=False)
        text_out, _ = self.text_lstm(packed)
        text_out, _ = pad_packed_sequence(text_out, batch_first=True)
        idx = (lengths - 1).to(text_out.device).view(-1, 1, 1).expand(-1, 1, text_out.size(-1))
        text_feat_out = text_out.gather(1, idx).squeeze(1)  # output at the last real word

        merge_feat = torch.cat([image_feat_out, text_feat_out], dim=-1)
        dense_out = F.relu(self.dense_layer1(merge_feat))
        dense_out = F.relu(self.dense_layer2(dense_out))
        if self.hp['n_classes'] == 1:
            return self.sigmoid(self.classification_layer(dense_out))
        return self.classification_layer(dense_out)
