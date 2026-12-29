
import torch
import torch.nn as nn
import math


class TimeEmbedding(nn.Module):
    """Sinusoidal embedding of t in [0, 1] followed by an MLP."""

    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim

        half_dim = embed_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim) * -emb)
        self.register_buffer('emb', emb)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.SiLU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

    def forward(self, t):
        # t in [0, 1], rescaled to [0, 1000]
        t = t.float() * 1000.0
        t = t.unsqueeze(-1)

        emb = t * self.emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        return self.mlp(emb)
