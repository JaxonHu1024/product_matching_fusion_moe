"""Shared building blocks for the fusion models.

These small modules (an MLP tower and a couple of score-shortcut heads) were
previously duplicated across several model files; they now live here so the
fusion models can share a single definition.
"""

import torch
import torch.nn as nn


class DNN(nn.Module):
    """A configurable MLP tower with optional BatchNorm / Dropout per layer."""

    def __init__(self, input_dim, hidden_units, activation=nn.GELU(), dropout=0.2, flag_last_norm=False):
        super(DNN, self).__init__()
        self.layers = nn.ModuleList()
        self.flag_last_norm = flag_last_norm
        self.activation = activation
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for i, hidden_unit in enumerate(hidden_units):
            self.layers.append(nn.Linear(input_dim, hidden_unit))
            input_dim = hidden_unit
            if (i + 1) < len(hidden_units) or flag_last_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_unit))
            else:
                self.batch_norms.append(None)
            if dropout:
                self.dropouts.append(nn.Dropout(dropout))
            else:
                self.dropouts.append(None)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = self.activation(x)
            if self.batch_norms[i]:
                x = self.batch_norms[i](x)
            if self.dropouts[i]:
                x = self.dropouts[i](x)
        return x


class DNN_X(nn.Module):
    """MLP head that appends image/text cross scores before the final layer."""

    def __init__(self, act_layer=nn.GELU(), drop=0.):
        super().__init__()

        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 16)
        self.fc4 = nn.Linear(18, 1)

        self.act = act_layer
        self.drop = nn.Dropout(drop)

    def forward(self, x, img_score, text_score):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.act(x)
        x = self.fc3(x)
        x = self.act(x)
        x = self.fc4(torch.cat([x, img_score, text_score], dim=1))
        return x


class DNN_X_BN(nn.Module):
    """BatchNorm variant of :class:`DNN_X`."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 16)
        self.fc4 = nn.Linear(18, 1)

        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(18)

        self.act = nn.GELU()

    def forward(self, x, img_score, text_score):
        x = self.bn1(self.act(self.fc1(x)))
        x = self.bn2(self.act(self.fc2(x)))
        x = self.bn3(torch.cat([self.act(self.fc3(x)), img_score, text_score], dim=1))
        x = self.fc4(x)
        return x


class CateEmbedding(nn.Module):
    """Embedding table for hashed category ids."""

    def __init__(self, embedding_dim=32):
        super(CateEmbedding, self).__init__()
        self.vocab_size = 1000
        self.embedding_dim = embedding_dim

        self.embedding = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.embedding_dim)

    def forward(self, input_cate_ids):
        return self.embedding(input_cate_ids)
