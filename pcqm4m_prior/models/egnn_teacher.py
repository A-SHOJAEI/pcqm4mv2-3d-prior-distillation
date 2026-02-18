from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool

from pcqm4m_prior.models.feature_encoder import CategoricalFeatureEncoder


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        rel = pos[src] - pos[dst]
        dist2 = (rel**2).sum(dim=-1, keepdim=True)
        edge_input = torch.cat([x[src], x[dst], dist2], dim=-1)
        m_ij = self.edge_mlp(edge_input)

        trans = rel * self.coord_mlp(m_ij)
        delta = torch.zeros_like(pos)
        delta.index_add_(0, dst, trans)
        pos = pos + delta

        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, m_ij)
        node_input = torch.cat([x, agg], dim=-1)
        x = x + self.node_mlp(node_input)
        return x, pos


class EGNNTeacherRegressor(nn.Module):
    def __init__(
        self,
        *,
        node_feature_dim: int,
        node_vocab_size: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.node_encoder = CategoricalFeatureEncoder(
            num_features=node_feature_dim,
            vocab_size=node_vocab_size,
            emb_dim=hidden_dim,
        )
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        x = self.node_encoder(batch.x)
        pos = batch.pos

        for layer, norm in zip(self.layers, self.norms):
            x, pos = layer(x, pos, batch.edge_index)
            x = norm(x)
            x = F.silu(x)
            x = self.dropout(x)

        graph_emb = global_mean_pool(x, batch.batch)
        pred = self.head(graph_emb).squeeze(-1)
        return pred, graph_emb
