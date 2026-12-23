"""Separate endpoint-only, GT trajectory, event-only, synthesis and joint objectives."""

import torch
from torch.nn import functional as F
from .geometry import grid, sample, resize, inside, splat


def robust(x, mask=None):
    err = (x.float().square() + 1e-6).sqrt().mean(1, keepdim=True)
    if mask is None:
        return err.mean()
    mask = mask.detach().float()
    return (err * mask).sum() / mask.sum().clamp_min(1)


def smooth(u, img):
    terms = []
    for d in (-1, -2):
        edge = torch.diff(img, dim=d).abs().mean(1, keepdim=True)
        terms.append((torch.diff(u, dim=d).abs() * (-8 * edge).exp()).mean())
    return sum(terms)


def endpoint_loss(endpoints, images):
    loss = 0.0
    for side in (0, 1):
        for i, weight in enumerate((0.2, 0.4, 1.0)[: len(endpoints[side])]):
            u = endpoints[side][i][0]
            other = endpoints[1 - side][i][0]
            h, w = u.shape[-2:]
            src, dst = [resize(im, (h, w)) for im in (images[side], images[1 - side])]
            loc = grid(u) + u
            mask = inside(loc, h, w)
            fb = u + sample(other, loc)
            trusted = fb.detach().norm(dim=1, keepdim=True) < 1 + 0.05 * u.detach().norm(
                dim=1, keepdim=True
            )
            photo = robust(src - sample(dst, loc), mask * (0.2 + 0.8 * trusted.float()))
            overflow = (
                F.relu(-loc) + F.relu(loc - loc.new_tensor([w - 1, h - 1]).view(1, 2, 1, 1))
            ).mean()
            loss = loss + weight * (
                photo + 0.05 * robust(fb, mask) + 0.01 * smooth(u, src) + 0.2 * overflow
            )
    return loss / 2


def image_loss(predictions, target):
    total = 0.0
    for i, (pred, weight) in enumerate(zip(predictions, (1.0, 0.1, 0.1))):
        if i:
            target = F.avg_pool2d(target, 2)
        total = total + weight * robust(pred - target)
    return total


def event_alignment(nodes, events):
    """Experimental coarse motion compensation, per-bin Eulerian shifts.
    For each interval project both reference shifts to its midpoint, then
    linearly approximate sub-bin displacements around that midpoint.
    """
    b, k, m, H, W = events.shape
    h, w = nodes.shape[-2:]
    vals = torch.stack((events.clamp_min(0), (-events).clamp_min(0)), 3)
    vals = F.adaptive_avg_pool2d(vals.flatten(0, 2), (h, w)).view(b, k, m, 2, h, w)
    refs = [nodes[:, 0], nodes[:, -1]]
    accum = [0.0, 0.0]
    penalty = 0.0
    alpha = torch.linspace(0, 1, m, device=events.device).view(1, m, 1, 1, 1)
    for j in range(k):
        a, z = nodes[:, j], nodes[:, j + 1]
        mid = (a + z) / 2
        payload = torch.cat([refs[0] - mid, refs[1] - mid, z - a], 1)
        mapped, den = splat(payload, mid)
        left, right, step = mapped.chunk(3, 1)
        penalty = penalty + F.relu(den - 1.5).square().mean()
        for r, shift in enumerate((left, right)):
            field = shift[:, None] + (0.5 - alpha) * step[:, None]
            # Uncovered sites retain their original event coordinates.
            warped, _ = splat(vals[:, j].flatten(0, 1), field.flatten(0, 1), normalize=False)
            accum[r] = accum[r] + warped.view(b, m, 2, h, w).sum(1)
    ref = vals.sum((1, 2))
    energy = ref.square().mean((-2, -1)).detach()
    contrast = sum(torch.log1p(a.square().mean((-2, -1)) / (energy + 1e-5)).mean() for a in accum) / 2
    return -contrast + 0.1 * penalty / k


def motion_loss(out, batch, selfsup=False):
    flow = out["flow_out"]
    total = 0.0
    for d in (0, 1):
        for i, weight in enumerate((0.25, 0.5, 1.0)):
            nodes = out["tracks"][d][i][0]
            peer = out["tracks"][1 - d][i][0]
            u = out["endpoints"][d][i][0]
            inv = flow["flow_t%d_dict" % d][2 - i]
            p = flow["forward"][2 - i][d]
            v = flow["valid"][2 - i][d]
            h, w = u.shape[-2:]
            xy = grid(u)
            accel = (nodes[:, 2:] + nodes[:, :-2] - 2 * nodes[:, 1:-1]).abs().mean()
            loc = xy + u
            back = sample(out["endpoints"][1 - d][i][0], loc)
            mask = inside(loc, h, w) & (
                (u + back).detach().norm(dim=1, keepdim=True) < 1 + 0.05 * u.norm(dim=1, keepdim=True)
            )
            peer_at = sample(peer.flatten(1, 2), loc).reshape_as(nodes)
            consistency = robust((nodes - u[:, None] - peer_at).flatten(1, 2), mask)
            cycle = robust(inv + sample(p, xy + inv), v * inside(xy + inv, h, w))
            loss = 0.01 * accel + 0.01 * consistency + 0.02 * cycle
            if not selfsup:
                gt = resize(batch["target"], (h, w))
                src = resize(batch["image_input%d" % d], (h, w))
                # Direct forward supervision also constrains paths before inversion.
                loss = loss + robust(src - sample(gt, xy + p), inside(xy + p, h, w))
                loss = loss + robust(
                    sample(src, xy + inv) - gt, inside(xy + inv, h, w) * (0.25 + 0.75 * v)
                )
            else:
                loss = loss + 0.01 * (inv - flow["initial"][2 - i][d]).abs().mean()
                if i == 0:
                    loss = loss + event_alignment(nodes, batch["event_motion"])
            total = total + weight * loss
    return total / 2


def objective(stage, out, batch):
    losses = {}
    if stage in ("endpoint", "joint"):
        losses["endpoint"] = endpoint_loss(
            out["endpoints"], [batch["image_input0"], batch["image_input1"]]
        )
        if "before_propagation" in out:
            before = endpoint_loss(
                out["before_propagation"], [batch["image_input0"], batch["image_input1"]]
            )
            losses["endpoint"] = losses["endpoint"] + 0.25 * before
    if stage in ("trajectory", "selfsup", "joint"):
        losses["motion"] = motion_loss(out, batch, stage == "selfsup")
    if stage in ("synthesis", "joint"):
        losses["image"] = image_loss(out["interp_out"], batch["target"])
    total = sum(
        v * (0.1 if stage == "joint" and name != "image" else 1.0) for name, v in losses.items()
    )
    return total, losses
