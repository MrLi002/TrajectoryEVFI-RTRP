"""Shared frame features, global soft matching and local residual search."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .blocks import conv_resblock_one, conv3x3
from .enhancement import PairEnhancer
from .propagation import FlowPropagation
from .geometry import grid, resize, scale_flow, offsets, candidates


def memory_call(fn, *args):
    if torch.is_grad_enabled() and any(torch.is_tensor(x) and x.requires_grad for x in args):
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


class PyramidEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv_resblock_one(3, 16)
        self.conv2 = conv_resblock_one(16, 32, 2)
        self.conv3 = conv_resblock_one(32, 64, 2)
        self.conv4 = conv_resblock_one(64, 96, 2)

    def forward(self, x):
        a = self.conv2(self.conv1(x))
        b = self.conv3(a)
        return self.conv4(b), b, a


def _tile(q, keys, xy, source_xy, valid_keys, valid_rows, temp):
    """Build one block of scores and reduce it in BOTH directions.
    Reverse partials carry a maximum, denominator and weighted coordinate sum.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        scores = torch.bmm(q, keys) / temp
        forward = scores.masked_fill(~valid_keys, -1e4) if valid_keys is not None else scores
        p = forward.softmax(-1)
        pos, peak = torch.bmm(p, xy), p.amax(-1)
        backward = scores.transpose(1, 2)
        if valid_rows is not None:
            backward = backward.masked_fill(~valid_rows, -1e4)
        mx = backward.amax(-1, keepdim=True)
        weights = (backward - mx).exp()
        return pos, peak, mx, weights.sum(-1, keepdim=True), torch.bmm(weights, source_xy)


def global_match(a, b, temp, valid=None):
    """Single correlation per image pair; stream rows at large resolutions."""
    n, _, h, w = a.shape
    xy = grid(a).flatten(2).transpose(1, 2)
    q = F.normalize(a.float(), dim=1).flatten(2).transpose(1, 2)
    keys = F.normalize(b.float(), dim=1).flatten(2)
    mask = None if valid is None else valid.flatten(2) >= 0.5
    # For a 256-square crop there are exactly 1024 queries. Bound one
    # float score block at 96 MiB even for large test images or batches.
    rows = min(1024, max(1, (96 << 20) // (4 * n * h * w)))
    coords, peaks = [], []
    maximum = None
    for start in range(0, h * w, rows):
        block = slice(start, start + rows)
        row_mask = None if mask is None else mask[:, :, block]
        pos, peak, m, z, u = memory_call(
            _tile, q[:, block], keys, xy, xy[:, block], mask, row_mask, temp
        )
        coords.append(pos)
        peaks.append(peak)
        if maximum is None:
            maximum, den, numer = m, z, u
        else:
            common = torch.maximum(maximum, m)
            old, add = (maximum - common).exp(), (m - common).exp()
            den, numer = den * old + z * add, numer * old + u * add
            maximum = common
    pos = torch.cat([torch.cat(coords, 1), numer / den], 0)
    peak = torch.cat([torch.cat(peaks, 1), den.squeeze(-1).reciprocal()], 0)
    flow = (pos - xy.repeat(2, 1, 1)).transpose(1, 2).reshape(2 * n, 2, h, w)
    return flow, peak.reshape(2 * n, 1, h, w)


class Local(nn.Module):
    def __init__(self, c, radius):
        super().__init__()
        self.register_buffer("off", offsets(radius), persistent=False)
        self.decoder = nn.Sequential(
            conv_resblock_one(c + 3 + len(self.off), 64), conv_resblock_one(64, 32), conv3x3(32, 2)
        )
        nn.init.zeros_(self.decoder[-1].bias)
        nn.init.normal_(self.decoder[-1].weight, std=1e-3)

    def forward(self, src, dst, u, conf, valid):
        b, _, h, w = src.shape
        u = scale_flow(u, (h, w))
        conf = resize(conf, (h, w))
        centers = grid(u) + u
        left = F.normalize(src.float(), dim=1).flatten(2)
        right = F.normalize(dst.float(), dim=1)
        if valid is not None:
            right = torch.cat((right, valid), 1)

        def corr(f1, f2, xy):
            z, ok = candidates(f2, xy, self.off, 0, xy.shape[2])
            if valid is not None:
                ok = ok & (z[:, -1:] > 0.99)
                z = z[:, :-1]
            return (f1[..., None] * z).sum(1).masked_fill(~ok[:, 0], -2.0)

        # All offsets and both directions share the batch. Standard training
        # crops fit in one block. Bound the main candidate tensor for larger maps.
        per_pixel = b * right.shape[1] * len(self.off) * 4
        limit = max(1, (256 << 20) // per_pixel)
        width = h * w if h * w <= limit else min(8192, limit)
        blocks = [
            memory_call(corr, a, right, loc)
            for a, loc in zip(left.split(width, 2), centers.flatten(2).split(width, 2))
        ]
        score = torch.cat(blocks, 1).transpose(1, 2).reshape(b, -1, h, w)
        p = (score / 0.07).softmax(1)
        expected = torch.einsum("bkhw,kc->bchw", p, self.off)
        delta = self.decoder(torch.cat((score, src, u, conf), 1))
        peak = p.amax(1, keepdim=True) * (score.amax(1, keepdim=True) > -2)
        return u + expected + delta, peak


class EndpointFlow(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.encoder = PyramidEncoder()
        self.enhance = nn.ModuleList([PairEnhancer(96, 4, 16), PairEnhancer(64, 1, 8)])
        self.propagate = nn.ModuleList([FlowPropagation(96, 0), FlowPropagation(64, 3)])
        self.refiners = nn.ModuleList([Local(64, 4), Local(32, 3)])

    def forward(self, frame0, frame1, valid=None, *, return_matches=False):
        batch = frame0.shape[0]
        paired = self.encoder(torch.cat([frame0, frame1], 0))
        result, matches = ([], []), ([], [])
        for i, src in enumerate(paired):
            h, w = src.shape[-2:]
            mask = None if valid is None else resize(valid, (h, w))
            both = (
                torch.ones_like(src[:, :1], dtype=torch.bool)
                if mask is None
                else (mask >= 0.5).repeat(2, 1, 1, 1)
            )
            if i < 2:
                src = memory_call(self.enhance[i], src, both)
            a, b = src.split(batch, 0)
            if i == 0:
                u, c = global_match(a, b, self.temperature, mask)
            else:
                dst = torch.cat((b, a), 0)
                u, c = self.refiners[i - 1](src, dst, u, c, both if mask is not None else None)
            size = (2 * h, 2 * w)
            c = c * both
            if i < 2:
                # Keep pre-propagation matches for auxiliary photometric supervision.
                if return_matches:
                    before = scale_flow(u, size)
                    matches[0].append((before[:batch],))
                    matches[1].append((before[batch:],))
                u = self.propagate[i](src, u, c, both)
            flow, conf = scale_flow(u, size), resize(c, size)
            result[0].append((flow[:batch], conf[:batch], a))
            result[1].append((flow[batch:], conf[batch:], b))
        return (result, matches) if return_matches else result
