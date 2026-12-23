"""Paired window attention for RGB matching. Windows never wrap image borders."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def position(h, w, c, device):
    # Relative to grid indices, independent of the number of padded rows/columns.
    freq = torch.exp(-math.log(10000) * torch.arange(c // 4, device=device) / (c // 4))
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    phase = torch.cat((x[..., None] * freq, y[..., None] * freq), dim=-1)
    return torch.cat((phase.sin(), phase.cos()), -1)[None]


class Attention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, dim, bias=False)
        self.key_value = nn.Linear(dim, dim * 2, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, src, dst, mask):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        q = split(self.query(src))
        k, v = self.key_value(dst).chunk(2, -1)
        z = F.scaled_dot_product_attention(q, split(k), split(v), attn_mask=mask)
        return self.out(z.transpose(1, 2).flatten(2))


class PairBlock(nn.Module):
    def __init__(self, dim, window, shift):
        super().__init__()
        self.window, self.shift = window, shift
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.self_attn = Attention(dim)
        self.cross_attn = Attention(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x, valid):
        b, c, h, w = x.shape  # first B windows and second B windows have identical masks
        k = min(self.window, max(h, w))
        s = k // 2 if self.shift and max(h, w) > k else 0
        pad = (s, (-(w + s)) % k, s, (-(h + s)) % k)
        rows, cols = (h + s + pad[3]) // k, (w + s + pad[1]) // k

        def partition(z):
            z = F.pad(z, pad).reshape(b, -1, rows, k, cols, k)
            return z.permute(0, 2, 4, 3, 5, 1).reshape(b * rows * cols, k * k, -1)

        ok = partition(valid).squeeze(-1).bool()
        # Avoid fully masked SDPA rows even on older CUDA kernels. All outputs
        # of a vacant window are discarded, including the temporary first key.
        keys = ok.clone()
        keys[:, 0] |= ~ok.any(-1)
        mask = keys[:, None, None, :]
        tokens = partition(x) * ok[..., None]
        z = self.norms[0](tokens)
        tokens = tokens + self.self_attn(z, z, mask)
        z = self.norms[1](tokens)
        a, d = z.chunk(2, 0)
        tokens = tokens + self.cross_attn(z, torch.cat((d, a), 0), mask)
        tokens = (tokens + self.ffn(self.norms[2](tokens))) * ok[..., None]
        y = tokens.reshape(b, rows, cols, k, k, c).permute(0, 5, 1, 3, 2, 4)
        return y.reshape(b, c, rows * k, cols * k)[:, :, s : s + h, s : s + w].contiguous()


class PairEnhancer(nn.Module):
    def __init__(self, dim, depth, window):
        super().__init__()
        self.blocks = nn.ModuleList(PairBlock(dim, window, i % 2) for i in range(depth))
        self.position_gain = nn.Parameter(torch.tensor(0.05))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, valid):
        _, c, h, w = x.shape
        p = position(h, w, c, x.device).permute(0, 3, 1, 2)
        x = x + (self.position_gain * p).to(x.dtype)
        for block in self.blocks:
            x = block(x, valid)
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous() * valid
