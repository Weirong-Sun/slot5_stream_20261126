"""Self-attn tokens; anchor queries neighbor token → shared + top-2 MoE.

No extra learnable query variable: Q/K/V from token states via MHA projections.
Rank bands are labels only: [1,4)|[4,12)|[13,24)|[25,50)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

RANK_BANDS = ((1, 4), (4, 12), (13, 24), (25, 50))
N_EXPERT = len(RANK_BANDS)
MAX_RANK = 50
GRID = 21
TOP_K = 2


def rank_to_expert(rank1: int) -> int | None:
    for e, (lo, hi) in enumerate(RANK_BANDS):
        if lo <= rank1 < hi:
            return e
    return None


class TokenSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_head: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, H, key_padding_mask=None):
        a, _ = self.attn(H, H, H, key_padding_mask=key_padding_mask, need_weights=False)
        H = self.norm1(H + a)
        H = self.norm2(H + self.ff(H))
        return H


def topk_gate(logits, k=TOP_K):
    k = min(k, logits.shape[-1])
    topv, topi = torch.topk(logits, k=k, dim=-1)
    topw = F.softmax(topv, dim=-1)
    gate = torch.zeros_like(logits)
    gate.scatter_(1, topi, topw)
    return gate, topi, topw


def _expert_mlp(d_model: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, d_model),
        nn.GELU(),
        nn.Linear(d_model, out_dim),
    )


class SeqNeighborMoE(nn.Module):
    def __init__(
        self,
        d_feat: int,
        d_model: int = 128,
        n_expert: int = N_EXPERT,
        grid: int = GRID,
        n_head: int = 4,
        n_layers: int = 2,
        top_k: int = TOP_K,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_expert = n_expert
        self.grid = grid
        self.top_k = top_k
        out_dim = grid * grid

        self.tok = nn.Sequential(
            nn.Linear(d_feat, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.layers = nn.ModuleList(
            [TokenSelfAttn(d_model, n_head) for _ in range(n_layers)]
        )
        # anchor (Q) queries all tokens (K/V) — projections inside MHA, no extra Q param token
        self.cross = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.cross_norm = nn.LayerNorm(d_model)
        # fuse context with the neighbor being asked about
        self.pair = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.router = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_expert),
        )
        self.shared = _expert_mlp(d_model, out_dim)
        self.experts = nn.ModuleList(
            [_expert_mlp(d_model, out_dim) for _ in range(n_expert)]
        )
        self.xy_head = nn.Linear(d_model, 2)

    def encode_tokens(self, x, mask):
        H = self.tok(x).unsqueeze(0)
        pad = (~mask).unsqueeze(0)
        for layer in self.layers:
            H = layer(H, key_padding_mask=pad)
        return H.squeeze(0)

    def pair_state(self, H, mask, ia, ib):
        """
        H [N,D], mask [N], ia/ib long [B] (or python lists).
        Anchor queries all tokens; then fuse with neighbor token Hb.
        """
        if not torch.is_tensor(ia):
            ia = torch.tensor(ia, device=H.device, dtype=torch.long)
        if not torch.is_tensor(ib):
            ib = torch.tensor(ib, device=H.device, dtype=torch.long)
        B = ia.shape[0]
        N, D = H.shape
        Hb_all = H.unsqueeze(0).expand(B, N, D)
        pad = (~mask).unsqueeze(0).expand(B, N)
        q = H[ia].unsqueeze(1)  # [B,1,D]
        ctx, attn_w = self.cross(
            q, Hb_all, Hb_all, key_padding_mask=pad, need_weights=True
        )
        ctx = self.cross_norm(q + ctx).squeeze(1)  # [B,D]
        Ha = H[ia]
        Hb = H[ib]
        z = self.pair(torch.cat([ctx, Hb, Ha - Hb, Ha * Hb], dim=-1))
        return z, attn_w.squeeze(1)

    def route_from_pair(self, z):
        gate_logits = self.router(z)
        gate, topi, topw = topk_gate(gate_logits, k=self.top_k)
        xy_hat = self.xy_head(z)
        shared_out = self.shared(z)
        routed = torch.stack([ex(z) for ex in self.experts], dim=1)
        mixed = shared_out + (gate.unsqueeze(-1) * routed).sum(1)
        grid_logits = mixed.view(-1, self.grid, self.grid)
        return grid_logits, gate, gate_logits, xy_hat, topi, topw, shared_out
