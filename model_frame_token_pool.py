"""Frame representation: learnable query over bottom MoE tokens.

Bottom = SeqNeighborMoE.encode_tokens (self-attn landmark tokens).
Frame = cross-attn(learnable query, tokens) → frame vector.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model_moe_seq_neighbor import SeqNeighborMoE


class FrameTokenPool(nn.Module):
    def __init__(self, bottom: SeqNeighborMoE, d_model: int | None = None, n_head: int = 4):
        super().__init__()
        self.bottom = bottom
        d = d_model or bottom.d_model
        self.d_model = d
        # one learnable frame query (the 可学习变量)
        self.frame_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    def encode_tokens(self, x, mask):
        return self.bottom.encode_tokens(x, mask)

    def forward_frame(self, x, mask):
        """
        x [N,F], mask [N] → z [D], attn [N]
        """
        H = self.encode_tokens(x, mask)  # [N,D]
        Hb = H.unsqueeze(0)  # [1,N,D]
        pad = (~mask).unsqueeze(0)
        q = self.frame_query.expand(1, -1, -1)
        ctx, attn = self.pool(q, Hb, Hb, key_padding_mask=pad, need_weights=True)
        z = self.norm(q + ctx).squeeze(0).squeeze(0)  # [D]
        z = self.out(z)
        return z, attn.squeeze(0).squeeze(0), H

    def freeze_bottom(self, freeze: bool = True):
        for p in self.bottom.parameters():
            p.requires_grad = not freeze
