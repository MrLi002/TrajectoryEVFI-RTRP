"""Measure the installed model without changing its architecture or training state."""

import argparse
import json
import statistics
import time
from collections import Counter
from unittest.mock import patch

import torch
from models.model import MyModel
from models import endpoint_flow, trajectory


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.size % 8 or a.size < 16 or a.repeat < 1 or a.batch_size < 1 or a.warmup < 0:
        p.error("Invalid size/batch/repeat count")
    torch.manual_seed(456)
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    m = MyModel(steps=a.steps).to(device).eval()
    b, h = a.batch_size, a.size
    batch = {
        k: torch.rand(b, c, h, h, device=device)
        for k, c in (
            ("image_input0", 3),
            ("image_input1", 3),
            ("event_input_0t", 16),
            ("event_input_t1", 16),
        )
    }
    batch["event_motion"] = torch.randn(b, a.steps, 8, h, h, device=device)
    batch["time"] = torch.full((b,), 0.5, device=device)
    calls = Counter()

    def count_rgb(*args):
        calls["global_score_tiles"] += 1
        return original_tile(*args)

    def count_local(*args):
        calls["local_rgb_tiles"] += 1
        return local(*args)

    def count_event(*args):
        calls["event_tiles"] += 1
        return event(*args)

    def count_encoder(*args):
        calls["event_encoder"] += 1

    def now():
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def forward():
        with torch.inference_mode(), torch.autocast(device.type, enabled=cuda):
            t0 = now()
            state = m.estimate_trajectory(batch)
            t1 = now()
            images = m.render_at_time(batch, state)["interp_out"]
            t2 = now()
            if not all(torch.isfinite(x).all().item() for x in images):
                raise FloatingPointError("Non-finite output")
            return [1000 * (t1 - t0), 1000 * (t2 - t1), 1000 * (t2 - t0)]

    original_tile = endpoint_flow._tile
    local = endpoint_flow.candidates
    event = trajectory.candidates
    hook = m.motion.encoder.register_forward_hook(count_encoder)
    with (
        patch.object(endpoint_flow, "_tile", count_rgb),
        patch.object(endpoint_flow, "candidates", count_local),
        patch.object(trajectory, "candidates", count_event),
    ):
        forward()
    hook.remove()
    print("Forward call counts:", dict(calls), flush=True)
    for _ in range(a.warmup):
        forward()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    timings = [forward() for _ in range(a.repeat)]
    report = {
        "params": sum(p.numel() for p in m.parameters()),
        "options": vars(a),
        "calls": dict(calls),
        "median_ms": dict(zip(("trajectory", "render", "total"), map(statistics.median, zip(*timings)))),
    }
    if cuda:
        report.update(
            gpu=torch.cuda.get_device_name(device),
            peak_MiB=torch.cuda.max_memory_allocated(device) / 2**20,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
