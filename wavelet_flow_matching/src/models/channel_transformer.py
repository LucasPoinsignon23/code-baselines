"""
Velocity network. Each channel is one token, attention runs across channels, and the time t enters through AdaLN-Zero.
"""

import torch
import torch.nn as nn


def _modulate(x, shift, scale):
    # x: [B, F, d], shift/scale: [B, d]
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class ChannelAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_model)
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))

    def zero_init(self):
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x, c):
        # x: [B, F, d], c: [B, d]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(c).chunk(6, dim=-1)
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out
        h = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h)
        return x


class WaveletChannelTransformer(nn.Module):
    """(x [B, total_coeffs, F], time_embed [B, time_embed_dim]) -> velocity [B, total_coeffs, F]"""

    def __init__(self, level_dims, level_start_indices, num_features,
                 d_model=128, depth=6, n_heads=8, time_embed_dim=128,
                 dropout=0.0, mlp_ratio=4.0, channel_embedding=True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"model.d_model ({d_model}) must be divisible by "
                             f"model.n_heads ({n_heads})")
        self.level_dims = list(level_dims)
        self.level_start = list(level_start_indices)
        self.num_features = int(num_features)
        self.d_model = int(d_model)

        self.channel_embedding = bool(channel_embedding)

        self.level_embed = nn.ModuleList([nn.Linear(d, d_model) for d in self.level_dims])
        if self.channel_embedding:
            self.channel_id = nn.Parameter(torch.zeros(self.num_features, d_model))
            nn.init.normal_(self.channel_id, std=0.02)
        else:
            self.register_parameter('channel_id', None)

        self.cond_proj = nn.Linear(time_embed_dim, d_model)

        self.blocks = nn.ModuleList(
            [ChannelAttnBlock(d_model, n_heads, dropout, mlp_ratio) for _ in range(depth)]
        )

        self.norm_out = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.level_head = nn.ModuleList([nn.Linear(d_model, d) for d in self.level_dims])

    def zero_init_conditioning(self):
        for blk in self.blocks:
            blk.zero_init()
        nn.init.zeros_(self.ada_out[-1].weight)
        nn.init.zeros_(self.ada_out[-1].bias)

    def forward(self, x, time_embed):
        xt = x.permute(0, 2, 1)                       # [B, F, total_coeffs]

        tok = None
        for l, (s, d) in enumerate(zip(self.level_start, self.level_dims)):
            emb = self.level_embed[l](xt[:, :, s:s + d])                      # [B, F, d_model]
            tok = emb if tok is None else tok + emb
        if self.channel_id is not None:
            tok = tok + self.channel_id.unsqueeze(0)

        c = self.cond_proj(time_embed)                # [B, d_model]
        h = tok
        for blk in self.blocks:
            h = blk(h, c)

        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        h = _modulate(self.norm_out(h), shift, scale)

        outs = [self.level_head[l](h) for l in range(len(self.level_dims))]
        out = torch.cat(outs, dim=-1)                 # [B, F, total_coeffs]
        return out.permute(0, 2, 1)
