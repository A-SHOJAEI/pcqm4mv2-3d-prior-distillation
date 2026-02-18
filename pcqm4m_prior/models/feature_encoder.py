from __future__ import annotations

import torch
from torch import nn


class CategoricalFeatureEncoder(nn.Module):
    """Embeds each categorical feature column and sums embeddings."""

    def __init__(self, num_features: int, vocab_size: int, emb_dim: int) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, emb_dim) for _ in range(num_features)]
        )
        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.long()
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        if x.shape[1] != len(self.embeddings):
            if x.shape[1] < len(self.embeddings):
                pad = torch.zeros(
                    x.shape[0], len(self.embeddings) - x.shape[1],
                    device=x.device, dtype=x.dtype,
                )
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, : len(self.embeddings)]

        out = 0
        for i, emb in enumerate(self.embeddings):
            out = out + emb(x[:, i])
        return out
