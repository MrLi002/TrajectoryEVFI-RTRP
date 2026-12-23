"""Source-domain RGB warp diagnostics. No GT image enters the network."""

import argparse
import json
import math
from pathlib import Path
from collections import defaultdict
import torch
from torch.nn import functional as F
from datasets import get_dataset
from datasets.base import rgb
from util.common import checkpoint, dataset_args, prediction_args, prepare_window, setup
from models.geometry import grid, inside, sample, query
from models.model import MyModel


class Statistics:
    def __init__(self, device):
        self.counts = defaultdict(lambda: torch.zeros(5, dtype=torch.float64, device=device))

    def add(self, name, region, valid, diff):
        keep = valid & region
        self.counts[name] += torch.stack(
            [
                region.sum().double(),
                keep.sum().double(),
                (diff.abs() * keep).sum(dtype=torch.float64),
                (diff.square() * keep).sum(dtype=torch.float64),
                torch.ones((), device=diff.device, dtype=torch.float64),
            ]
        )

    def report(self):
        result = {}
        for key, value in self.counts.items():
            total, n, ae, se, pairs = value.tolist()
            result[key] = dict(
                directions_evaluated=int(pairs),
                pixels=int(total),
                valid=int(n),
                coverage=n / total if total else None,
                mae=ae / (3 * n) if n else None,
                psnr=-10 * math.log10(max(se / (3 * n), 1e-15)) if n else None,
            )
        return result


@torch.inference_mode()
def evaluate_window(model, window, ds, scene, start, end, args, stats):
    motion = model.stage != "endpoint"
    shared, _ = prepare_window(window, args, motion)
    h, w = window.first.shape[-2:]
    if motion:
        e = shared["event_motion"]
        active = [
            F.max_pool2d(e[:, j, :, :h, :w].abs().sum(1, keepdim=True), 3, 1, 1) > 0 for j in (0, -1)
        ]
        del e
    with torch.autocast(args.device.type, enabled=args.device.type == "cuda"):
        state = model.estimate_trajectory(shared)
    shared.pop("event_motion", None)
    images = [shared[f"image_input{d}"][:, :, :h, :w] for d in (0, 1)]
    xy = grid(images[0])
    flows = [state["endpoints"][d][-1][0][:, :, :h, :w] for d in (0, 1)]
    all_pixels = torch.ones_like(xy[:, :1], dtype=torch.bool)
    for d, u in enumerate(flows):
        loc = xy + u
        stats.add("endpoint", all_pixels, inside(loc, h, w), sample(images[1 - d], loc) - images[d])
    if not motion:
        return
    for j in range(start + 1, end):
        t = torch.tensor([ds.target_time(scene, start, j, end)], device=args.device)
        target = rgb(scene.images[j]).unsqueeze(0).to(args.device)
        for d, u in enumerate(flows):
            linear = xy + (1 - t if d else t) * u
            nodes = state["tracks"][d][-1][0]
            actual = xy + query(nodes, t)[:, :, :h, :w]
            common = inside(linear, h, w) & inside(actual, h, w)
            for name, loc in (("linear", linear), ("trajectory", actual)):
                diff = sample(target, loc) - images[d]
                stats.add(name + "/own", all_pixels, inside(loc, h, w), diff)
                for region, mask in (
                    ("all", all_pixels),
                    ("sparse", ~active[d]),
                    ("active", active[d]),
                ):
                    stats.add(name + "/common/" + region, mask, common, diff)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    dataset_args(p)
    prediction_args(p)
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--eval_stride", type=int, default=0)
    p.add_argument("--max_windows", type=int, default=0)
    p.add_argument("--save_root", type=Path, default=Path("eval/motion"))
    a = p.parse_args()
    if a.eval_stride < 0 or a.max_windows < 0:
        p.error("stride and max_windows must be non-negative")
    setup(a)
    ck = checkpoint(a.checkpoint)
    model = MyModel(**ck["config"])
    model.load_state_dict(ck["model"])
    a.stage = ck["stage"]
    model.set_stage(a.stage)
    for key in ("steps", "motion_bins", "voxel_bins"):
        setattr(a, key, ck["config"][key])
    del ck
    model.to(a.device).eval()
    ds = get_dataset(a, a.split).configure(a)
    stats = defaultdict(lambda: Statistics(a.device))
    windows = 0
    for scene_index, skip, starts in ds.groups:
        scene = ds.scenes[scene_index]
        for start in starts:
            end = start + skip + 1
            evaluate_window(model, ds.window(scene, start, end), ds, scene, start, end, a, stats[skip])
            windows += 1
            if a.max_windows and windows >= a.max_windows:
                break
        if a.max_windows and windows >= a.max_windows:
            break
    a.save_root.mkdir(parents=True, exist_ok=True)
    report = dict(windows=windows, options=vars(a), skips={k: v.report() for k, v in stats.items()})
    text = json.dumps(report, indent=2, default=str, allow_nan=False)
    (a.save_root / "motion.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
