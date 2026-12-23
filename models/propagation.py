"""Confidence-weighted flow and time-dependent trajectory residual propagation.

All spatial associations live in one source image. The two endpoint directions
stay separate along batch. No [B, time, pixels, pixels] attention is formed.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _flat(t):
    return t.flatten(2).transpose(1, 2).contiguous()


def _pool_sources(data, valid, limit=4096):
    # For large maps use masked cell statistics. Numerators and denominators
    # are pooled together, so an eventless cell never becomes a value source.
    h, w = data.shape[-2:]
    if h * w <= limit:
        return data
    side = math.ceil(math.sqrt(h * w / limit))
    while math.ceil(h / side) * math.ceil(w / side) > limit:
        side += 1

    def pool(x):
        return F.avg_pool2d(x, side, side, ceil_mode=True, count_include_pad=False)

    return pool(data * valid) / pool(valid).clamp_min(1e-8)


def _weighted(scores, payload):
    """Normalize each node separately by its transported reliability mass.

    payload = [g_1 * dx_1, g_1 * dy_1, g_1, ..., g_K].
    This realizes softmax(score + log(g)) without repeating scores K times.
    """
    prob = scores.softmax(-1)
    if payload.ndim == 3:
        packed = torch.bmm(prob, payload)
    else:
        b, m, n = prob.shape
        packed = torch.bmm(prob.reshape(b * m, 1, n), payload.reshape(b * m, n, -1)).view(b, m, -1)
    packed = packed.unflatten(-1, (-1, 3))
    den = packed[..., 2:]
    avg = packed[..., :2] / den.clamp_min(1e-8)
    return torch.where(den > 1e-7, avg, 0.0), den > 1e-7


class SpatialPropagation(nn.Module):
    """radius=0 uses global keys. Positive radii use exact local neighborhoods."""

    def __init__(self, channels, radius, motion_scale=None):
        super().__init__()
        self.embed = nn.Conv2d(channels, 16, 1, bias=False)
        self.radius = radius
        self.motion_scale = motion_scale
        self.log_temperature = nn.Parameter(torch.tensor(math.log(8.0)))
        rng = torch.arange(-radius, radius + 1)
        self.register_buffer("offsets", torch.cartesian_prod(rng, rng), persistent=False)

    def _tile(self, query, keys, start, width):
        # Query and key layout: 16 appearance, dx, dy, confidence, valid, payload.
        with torch.autocast(device_type=query.device.type, enabled=False):
            b, m, _ = query.shape
            if self.radius:
                pos = torch.arange(start, start + m, device=keys.device)
                y = pos[:, None] // width + self.offsets[:, 0]
                x = pos[:, None] % width + self.offsets[:, 1]
                inside = (y >= 0) & (y < keys.size(1) // width) & (x >= 0) & (x < width)
                idx = (y * width + x).clamp(0, keys.size(1) - 1)
                data = keys[:, idx]
                ok = inside[None] & (data[..., 19] > 0)
                k = data[..., :16]
                scores = (query[:, :, None, :16] * k).sum(-1)
                key_info = data[..., 16:19]
            else:
                data = keys
                ok = data[:, None, :, 19] > 0
                k = F.normalize(data[..., :16], dim=-1)
                scores = torch.bmm(query[..., :16], k.transpose(1, 2))
                key_info = data[:, None, :, 16:19]
            scores = scores * self.log_temperature.exp().clamp(1.0, 20.0)
            if self.motion_scale is not None:
                # Weak endpoint confidence relaxes the motion penalty.
                dx = (query[:, :, None, 16] - key_info[..., 0]).abs()
                dy = (query[:, :, None, 17] - key_info[..., 1]).abs()
                trust = query[:, :, None, 18] * key_info[..., 2]
                scores = scores - ((dx + dy) * trust / self.motion_scale).clamp_max(40)
            scores = scores.masked_fill(~ok, -1e4)
            # Invalid keys contain zero mass, including fully masked rows.
            avg, support = _weighted(scores, data[..., 20:])
            support = support & ok.any(-1)[:, :, None, None] & (query[:, :, None, 19:20] > 0)
            return torch.where(support, avg, 0.0), support

    def forward(self, feature, flow, conf, values, reliability, valid):
        """Return [B,T,2,H,W] values and [B,T,1,H,W] coverage."""
        b, t, _, h, w = values.shape
        feat = self.embed(feature).float()
        with torch.autocast(device_type=feat.device.type, enabled=False):
            feat = F.normalize(F.interpolate(feat, (h, w), mode="bilinear", align_corners=False), dim=1)
            ok = valid.float()
            info = torch.cat((feat, flow.float(), conf.float().clamp(0, 1), ok), 1)
            g = reliability.float().clamp(0, 1) * ok[:, None]
            payload = torch.cat((values.float() * g, g), 2).flatten(1, 2)
            data = torch.cat((info, payload), 1)
            if not self.radius:
                data = _pool_sources(data, ok)
            keys = _flat(data)
            n = len(self.offsets) if self.radius else keys.size(1)
            # Limit the largest gathered local tensor or global score tile.
            per_query = b * n * (keys.size(-1) if self.radius else 1)
            tile = max(1, min(8192, (12 * 1024**2) // per_query))
            blocks = []
            for i, q in enumerate(_flat(info).split(tile, 1)):
                args = (q, keys, i * tile, w)
                if torch.is_grad_enabled() and (q.requires_grad or keys.requires_grad):
                    out = checkpoint(self._tile, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    out = self._tile(*args)
                blocks.append(out)

            def restore(chunks):
                return torch.cat(chunks, 1).permute(0, 2, 3, 1).reshape(b, t, -1, h, w)

            return tuple(restore(chunks) for chunks in zip(*blocks))


class FlowPropagation(SpatialPropagation):
    def forward(self, feature, flow, confidence, valid):
        c = confidence.float().clamp(0, 1) * valid
        propagated, support = super().forward(feature, flow, c, flow[:, None], c[:, None], valid)
        return torch.where(support[:, 0], c * flow + (1 - c) * propagated[:, 0], flow)


class TrajectoryPropagation(SpatialPropagation):
    def forward(self, feature, flow, conf, delta, gate, valid):
        # Low reliability nodes can receive motion but are not trusted as donors.
        g = gate.float().clamp(0, 1) * valid[:, None]
        donors = torch.where(g >= 0.05, g, 0.0)
        propagated, _ = super().forward(feature, flow, conf, delta, donors, valid)
        # Gate each local update ONCE. With no donor, keep the original gated
        # local update. Coarser residuals are added separately by TrajectoryLevel.
        return g * delta + (1 - g) * propagated
