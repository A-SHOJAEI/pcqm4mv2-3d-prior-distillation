from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import TransformerConv, global_add_pool

from pcqm4m_prior.models.feature_encoder import CategoricalFeatureEncoder


class GraphTransformerStudent(nn.Module):
    def __init__(
        self,
        *,
        node_feature_dim: int,
        edge_feature_dim: int,
        node_vocab_size: int,
        edge_vocab_size: int,
        hidden_dim: int,
        num_layers: int,
        heads: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.node_encoder = CategoricalFeatureEncoder(
            num_features=node_feature_dim,
            vocab_size=node_vocab_size,
            emb_dim=hidden_dim,
        )
        self.edge_encoder = CategoricalFeatureEncoder(
            num_features=edge_feature_dim,
            vocab_size=edge_vocab_size,
            emb_dim=hidden_dim,
        )

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                TransformerConv(
                    hidden_dim,
                    hidden_dim // heads,
                    heads=heads,
                    dropout=dropout,
                    edge_dim=hidden_dim,
                    beta=True,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        x = self.node_encoder(batch.x)
        edge_attr = self.edge_encoder(batch.edge_attr)

        for conv, norm in zip(self.layers, self.norms):
            h = conv(x, batch.edge_index, edge_attr=edge_attr)
            x = norm(x + h)
            x = torch.relu(x)
            x = self.dropout(x)

        graph_emb = global_add_pool(x, batch.batch)
        pred = self.head(graph_emb).squeeze(-1)
        return pred, graph_emb
