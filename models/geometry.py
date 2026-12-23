"""All vectors use x,y channel order in local pixel units."""

import torch
from torch.nn import functional as F


def grid(x):
    b, _, h, w = x.shape
    y, u = torch.meshgrid(
        torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
    )
    return torch.stack((u, y)).float()[None].expand(b, -1, -1, -1)


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def scale_flow(u, size):
    h, w = u.shape[-2:]
    return resize(u, size) * u.new_tensor([size[1] / w, size[0] / h]).view(1, 2, 1, 1)


def sample(x, coords):
    h, w = x.shape[-2:]
    scale = coords.new_tensor([2 / max(1, w - 1), 2 / max(1, h - 1)])
    return F.grid_sample(
        x.float(), coords.permute(0, 2, 3, 1).float() * scale - 1, mode="bilinear", align_corners=True
    )


def inside(coords, h, w):
    x, y = coords[:, :1], coords[:, 1:2]
    return (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)


def offsets(radius, stride=1):
    return torch.tensor(
        [
            (x * stride, y * stride)
            for y in range(-radius, radius + 1)
            for x in range(-radius, radius + 1)
        ],
        dtype=torch.float32,
    )


def candidates(data, centers, off, start, end):
    """Grid-sample a block of pixels. Returns B,C,block,neighbors and validity."""
    loc = centers.flatten(2)[:, :, start:end, None] + off.T[None, :, None, :]
    return sample(data, loc), inside(loc, *data.shape[-2:])


def splat(value, flow, weight=None, normalize=True):
    """Differentiable bilinear scatter. Coverage has one channel, before normalization."""
    b, c, h, w = value.shape
    value = value.float().flatten(2)
    x, y = (grid(flow) + flow.float()).flatten(2).unbind(1)
    x0, y0 = x.floor(), y.floor()
    out = value.new_zeros(b, c, h * w)
    den = value.new_zeros(b, 1, h * w)
    for xx, wx in ((x0, 1 - (x - x0)), (x0 + 1, x - x0)):
        for yy, wy in ((y0, 1 - (y - y0)), (y0 + 1, y - y0)):
            valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
            a = (wx * wy * valid)[:, None]
            if weight is not None:
                a = a * weight.reshape(b, 1, -1)
            idx = (yy * w + xx).long().clamp(0, h * w - 1)[:, None]
            out.scatter_add_(2, idx.expand(-1, c, -1), a * value)
            den.scatter_add_(2, idx, a)
    if normalize:
        out = out / den.clamp_min(1e-6)
    return out.view(b, c, h, w), den.view(b, 1, h, w)


def query(seq, t):
    """Interpolate B,K+1,C,H,W including t=1. Each sample can have a different t."""
    s = t.reshape(-1).to(seq.device, torch.float32).clamp(0, 1) * (seq.shape[1] - 1)
    i = s.long().clamp(max=seq.shape[1] - 2)
    rows = torch.arange(seq.size(0), device=seq.device)
    return torch.lerp(seq[rows, i].float(), seq[rows, i + 1].float(), (s - i).view(-1, 1, 1, 1))
