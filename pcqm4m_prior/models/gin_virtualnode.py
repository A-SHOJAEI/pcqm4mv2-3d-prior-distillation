from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GINConv, global_add_pool

from pcqm4m_prior.models.feature_encoder import CategoricalFeatureEncoder


class MLP(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GINVirtualNodeRegressor(nn.Module):
    """GIN with a learned virtual node for graph-level regression."""

    def __init__(
        self,
        *,
        node_feature_dim: int,
        edge_feature_dim: int,
        node_vocab_size: int,
        edge_vocab_size: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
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

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.virtual_node_mlp = nn.ModuleList()

        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(nn=mlp))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
            self.virtual_node_mlp.append(MLP(hidden_dim, dropout))

        self.virtualnode_embedding = nn.Embedding(1, hidden_dim)
        nn.init.zeros_(self.virtualnode_embedding.weight)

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

        virtualnode = self.virtualnode_embedding(
            torch.zeros(batch.num_graphs, dtype=torch.long, device=x.device)
        )

        for conv, bn, v_mlp in zip(self.convs, self.batch_norms, self.virtual_node_mlp):
            x = x + virtualnode[batch.batch]
            x = conv(x, batch.edge_index)
            x = x + edge_attr.mean(dim=0, keepdim=True)
            x = bn(x)
            x = torch.relu(x)
            x = self.dropout(x)

            vn_update = global_add_pool(x, batch.batch) + virtualnode
            virtualnode = virtualnode + v_mlp(vn_update)

        graph_emb = global_add_pool(x, batch.batch)
        pred = self.head(graph_emb).squeeze(-1)
        return pred, graph_emb
