"""Trajectory-aligned event observations and bidirectional recurrent refinement."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .blocks import conv_resblock_one, conv3x3
from .endpoint_flow import memory_call
from .propagation import TrajectoryPropagation
from .geometry import candidates, grid, offsets, resize, scale_flow


class EventEncoder(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.fine = conv_resblock_one(bins, 8)
        self.mid = conv_resblock_one(8, 16, 2)
        self.coarse = conv_resblock_one(16, 32, 2)

    def forward(self, x):
        a = self.fine(x)
        b = self.mid(a)
        return self.coarse(b), b, a


class GRUWeights(nn.Module):
    """One direction of the grouped recurrence. Names match the previous weights."""

    def __init__(self, c):
        super().__init__()
        self.gates = conv3x3(2 * c, 2 * c)
        self.proposal = conv3x3(2 * c, c)


class AlignEvents(nn.Module):
    def __init__(self, c, radius, stride):
        super().__init__()
        self.register_buffer("off", offsets(radius, stride), persistent=False)
        self.key_value = nn.Conv2d(c, c * 2, 1)
        self.query = nn.Conv2d(c + 4, c, 1)
        self.reliable = nn.Conv2d(c + 2, 1, 1)

    def forward(self, features, activity, center, context, endpoint, segment):
        b, c, h, w = features.shape
        q = self.query(torch.cat([context, endpoint / 20, segment], 1))
        q = F.normalize(q.float(), dim=1).flatten(2)
        data = torch.cat((self.key_value(features), activity), 1)
        outputs = []
        # Limit the largest sampled tensor, preserving all neighbors.
        width = min(8192, max(1, (256 << 20) // (b * (2 * c + 1) * len(self.off) * 4)))
        for start in range(0, h * w, width):
            stop = min(start + width, h * w)
            z, valid = candidates(data, center, self.off, start, stop)
            key, val, active = z.split((c, c, 1), 1)
            active = active.clamp(0, 1)
            valid = valid & (active > 0)
            logits = (q[:, :, start:stop, None] * F.normalize(key.float(), dim=1)).sum(
                1, keepdim=True
            ) * 6
            p = logits.masked_fill(~valid, -1e4).softmax(-1) * valid
            feat = (p * val).sum(-1)
            d = (p * self.off.T[None, :, None, :]).sum(-1)
            outputs.append(torch.cat((feat, d, (p * active).sum(-1), p.amax(-1)), 1))
        z = torch.cat(outputs, 2).reshape(b, c + 4, h, w)
        feature, shift, info = z.split((c, 2, 2), 1)
        reliability = self.reliable(torch.cat((feature, info), 1)).sigmoid() * info[:, :1]
        return feature, shift, reliability


class TrajectoryLevel(nn.Module):
    def __init__(self, context_channels, c, radius, stride):
        super().__init__()
        self.context = nn.Conv2d(context_channels, c, 1)
        self.align = AlignEvents(c, radius, stride)
        self.input = conv3x3(c + 14, c)
        self.left, self.right = GRUWeights(c), GRUWeights(c)
        self.mix = nn.Conv2d(c * 2, c, 1)
        self.node = nn.Sequential(conv_resblock_one(c * 2, c), conv3x3(c, 2))
        nn.init.normal_(self.node[-1].weight, std=0.001)
        nn.init.zeros_(self.node[-1].bias)
        # H/4 global, H/2 9x9 and H 5x5. Scale is measured in local pixels.
        window, sigma = {96: (0, 2.0), 64: (4, 4.0), 32: (2, 8.0)}[context_channels]
        self.propagate = TrajectoryPropagation(context_channels, window, sigma)
        self.hint = nn.Conv2d(c, 8, 1)

    def observe(self, ev, active, center, ctx, u, step, confidence, phase):
        feat, d, g = self.align(ev, active, center, ctx, u, step)
        x = torch.cat([feat, d, step, g, confidence, phase.expand(u.size(0), -1, *u.shape[-2:])], 1)
        return F.silu(self.input(x)), g

    @staticmethod
    def recurrent_step(pair, state, gw, gb, pw, pb):
        # Each group owns its input/state and learned parameters. The second
        # group traverses the temporal axis in reverse. Nothing crosses groups.
        x = torch.cat([pair, state], dim=2).flatten(1, 2)
        gates = F.conv2d(x, gw, gb, padding=1, groups=2).unflatten(1, (2, -1))
        r, z = gates.sigmoid().chunk(2, dim=2)
        y = torch.cat([pair, r * state], dim=2).flatten(1, 2)
        proposal = F.conv2d(y, pw, pb, padding=1, groups=2).unflatten(1, (2, -1)).tanh()
        return (1 - z) * state + z * proposal

    def recurrent(self, x):
        # Keep old left.* and right.* state_dict keys and optimizer ordering.
        def packed(l, r):
            return torch.cat((l.weight, r.weight), 0), torch.cat((l.bias, r.bias), 0)

        weights = (
            *packed(self.left.gates, self.right.gates),
            *packed(self.left.proposal, self.right.proposal),
        )
        n, k, c, h, w = x.shape
        state = x.new_zeros(n, 2, c, h, w)
        left, right = [], []
        for j in range(k):
            pair = torch.stack((x[:, j], x[:, k - 1 - j]), 1)
            state = memory_call(self.recurrent_step, pair, state, *weights)
            left.append(state[:, 0])
            right.append(state[:, 1])
        return left, right[::-1]

    def forward(self, endpoint, encoded, previous, valid):
        u, confidence, src = endpoint
        n, _, h, w = u.shape
        ctx = resize(self.context(src), (h, w))
        k = sum(block[0].shape[1] for block in encoded)
        t = torch.linspace(0, 1, k + 1, device=u.device).view(1, k + 1, 1, 1, 1)
        weight = 4 * t * (1 - t)
        linear = t * u[:, None]
        base = (
            torch.zeros_like(linear)
            if previous is None
            else scale_flow(previous.flatten(0, 1), (h, w)).reshape_as(linear)
        )
        prior = linear + weight * base
        xy = grid(u)[:, None]
        phase = (torch.arange(k, device=u.device, dtype=torch.float32) + 0.5)[:, None] / k
        angle = phase * (u.new_tensor([1.0, 2.0, 4.0, 8.0]) * math.pi)
        codes = torch.cat((angle.sin(), angle.cos()), 1)[None, :, :, None, None]
        inputs, gates = [], []
        start = 0
        for ev, act in encoded:
            count = ev.size(1)

            def across(x):
                return x[:, None].expand(-1, count, -1, -1, -1).flatten(0, 1)

            stop = start + count
            a, b = prior[:, start:stop], prior[:, start + 1 : stop + 1]
            phase = codes[:, start:stop].expand(n, -1, -1, -1, -1).flatten(0, 1)
            f, g = memory_call(
                self.observe,
                ev.flatten(0, 1),
                act.flatten(0, 1),
                (xy + (a + b) * 0.5).flatten(0, 1),
                across(ctx),
                across(u),
                (b - a).flatten(0, 1),
                across(confidence),
                phase,
            )
            inputs.append(f.unflatten(0, (n, count)))
            gates.append(g.unflatten(0, (n, count)))
            start = stop
        encoded.clear()
        del ev, act
        gate = torch.cat(gates, 1)
        left, right = self.recurrent(torch.cat(inputs, 1))
        del inputs, gates
        # The time-local output heads have no recurrence and can run in batches.
        width = time_width(n, h, w)
        mixed, hints = [], []
        for j in range(0, k, width):
            l = torch.stack(left[j : j + width], 1)
            r = torch.stack(right[j : j + width], 1)
            f = self.mix(torch.cat((l, r), 2).flatten(0, 1))
            mixed.append(f.unflatten(0, (n, l.size(1))))
            hints.append(self.hint(f).unflatten(0, (n, l.size(1))))
        del left, right
        merged = torch.cat(mixed, 1)
        del mixed
        updates = []
        for j in range(0, k - 1, width):
            stop = min(j + width, k - 1)
            pair = torch.cat((merged[:, j:stop], merged[:, j + 1 : stop + 1]), 2)
            delta = memory_call(self.node, pair.flatten(0, 1)).unflatten(0, (n, stop - j))
            updates.append(delta)
        node_gate = torch.maximum(gate[:, :-1], gate[:, 1:])
        delta = self.propagate(src, u, confidence, torch.cat(updates, 1), node_gate, valid)
        zero = torch.zeros_like(u[:, None])
        raw = base + torch.cat([zero, delta, zero], 1)
        return raw, linear + weight * raw, torch.cat([gate, torch.cat(hints, 1)], 2)


def time_width(directions, h, w):
    """Four intervals per direction, reduced automatically for large images."""
    return max(1, min(4, (4 * 1024 * 1024) // (directions * h * w)))


class TrajectoryNet(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.encoder = EventEncoder(bins)
        self.levels = nn.ModuleList(
            [TrajectoryLevel(96, 32, 3, 2), TrajectoryLevel(64, 16, 2, 1), TrajectoryLevel(32, 8, 1, 1)]
        )

    def forward(self, endpoints, events, source_validity=None):
        b, k, _, h, w = events.shape
        features = [[], [], []]
        width = time_width(2 * b, h, w)
        for j in range(0, k, width):
            end = min(j + width, k)
            # Reverse the matching time slice, its internal bins and polarity.
            block = torch.cat([events[:, j:end], -events[:, k - end : k - j].flip((1, 2))], 0)
            x = block.flatten(0, 1)
            layers = memory_call(self.encoder, x)
            activity = F.max_pool2d(x.abs().sum(1, keepdim=True), 3, 1, 1).clamp(0, 1)
            for data, buf in zip(layers, features):
                mask = F.adaptive_max_pool2d(activity, data.shape[-2:])
                buf.append((data.unflatten(0, (2 * b, end - j)), mask.unflatten(0, (2 * b, end - j))))
        del x, block, layers, activity, data, mask, buf
        raw = None
        tracks = ([], [])
        for i, level in enumerate(self.levels):
            pair = tuple(torch.cat(tensors, 0) for tensors in zip(endpoints[0][i], endpoints[1][i]))
            valid = (
                torch.ones_like(pair[1], dtype=torch.bool)
                if source_validity is None
                else (resize(source_validity, pair[0].shape[-2:]) >= 0.5).repeat(2, 1, 1, 1)
            )
            raw, nodes, hints = level(pair, features[i], raw, valid)
            tracks[0].append((nodes[:b], hints[:b]))
            tracks[1].append((nodes[b:].flip(1), hints[b:].flip(1)))
        return tracks
