"""Device-independent backward sampling with explicit checkpoint conventions."""

import torch
from torch.nn import functional as F


def backward_warp(
    x, flow, align_corners=True, threshold=0.999, *, return_mask=False, source_validity=None
):
    """Warp x, optionally reporting sampling validity in the original image.

    A supplied source_validity excludes padding from the returned mask while
    preserving the warped tensor used by the original synthesis network.
    """
    n, _, h, w = x.shape
    # Grid arithmetic is float32 for stable autocast behavior, as in the source.
    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=torch.float32),
        torch.arange(w, device=x.device, dtype=torch.float32),
        indexing="ij",
    )
    gx = 2 * (xx[None] + flow[:, 0].float()) / max(w - 1, 1) - 1
    gy = 2 * (yy[None] + flow[:, 1].float()) / max(h - 1, 1) - 1
    grid = torch.stack((gx, gy), dim=-1)
    # Float32 sampling also works on CPU, where grid_sample lacks float16 support.
    out = F.grid_sample(x.float(), grid, align_corners=align_corners)
    mask = F.grid_sample(torch.ones((n, 1, h, w), device=x.device), grid, align_corners=align_corners)
    warped = out * (mask >= threshold).to(out.dtype)
    if return_mask:
        if source_validity is not None:
            mask = F.grid_sample(source_validity.float(), grid, align_corners=align_corners)
        return warped, (mask >= threshold).to(out.dtype)
    return warped
