"""Query trajectories and scatter source-domain fields to the target."""

import torch
from torch import nn
from .geometry import grid, query, sample, splat, resize
from .blocks import conv3x3, conv_resblock_one


def project_pair(track0, track1, end0, end1, time, source_valid):
    # Query before joining to avoid copying two full resolution trajectories.
    p0, p1 = query(track0[0], time), query(track1[0], time)
    p = torch.cat([p0, p1], 0)
    q = torch.cat([p1, p0], 0)
    u = torch.cat([end0[0], end1[0]], 0)
    conf = torch.cat([end0[1], end1[1]], 0)
    length = track0[1].shape[1]
    ht = (time * length - 0.5) / (length - 1)
    info = torch.cat([query(track0[1], ht), query(track1[1], ht)], 0)
    reliability = info[:, :1]
    discrepancy = torch.linalg.vector_norm(p - u - sample(q, grid(u) + u), dim=1, keepdim=True)
    tau = torch.cat([time, 1 - time]).view(-1, 1, 1, 1)
    nonlinear = p - tau * u
    quality = (0.05 + 0.95 * conf) * (0.25 + 0.75 * reliability) / (1 + discrepancy)
    if source_valid is not None:
        quality = quality * resize(source_valid, p.shape[-2:]).repeat(2, 1, 1, 1)
    payload = torch.cat([-p, conf, reliability, nonlinear, discrepancy, info[:, 1:]], 1)
    out, den = splat(payload, p, quality)
    support = (den > 1e-6).float()
    aux = torch.cat([out[:, 2:], support], 1)
    return zip(p.chunk(2), out[:, :2].chunk(2), aux.chunk(2), support.chunk(2))


class InverseFlow(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.refine = nn.Sequential(
            conv_resblock_one(4 + 28 + 2 * bins, 32), conv_resblock_one(32, 16), conv3x3(16, 4)
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, endpoints, tracks, batch):
        t = batch["time"].float().reshape(-1)
        events = torch.cat([batch["event_input_0t"], batch["event_input_t1"]], 1)
        out = {key: [] for key in ("flow_t0_dict", "flow_t1_dict", "aux", "valid", "forward", "initial")}
        for i in (2, 1, 0):
            sides = project_pair(
                tracks[0][i],
                tracks[1][i],
                endpoints[0][i],
                endpoints[1][i],
                t,
                batch.get("source_validity"),
            )
            (p0, f0, h0, v0), (p1, f1, h1, v1) = sides
            aux = torch.cat([h0, h1], 1)
            inp = torch.cat([f0, f1, aux, resize(events, f0.shape[-2:])], 1)
            a, b = self.refine(inp).chunk(2, 1)
            out["flow_t0_dict"].append(f0 + a)
            out["flow_t1_dict"].append(f1 + b)
            out["aux"].append(aux)
            out["valid"].append((v0, v1))
            out["forward"].append((p0, p1))
            out["initial"].append((f0, f1))
        return out
