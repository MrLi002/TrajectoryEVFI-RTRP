"""Interpolate a pair without a GT frame, given the complete event interval."""

import argparse
from pathlib import Path
import numpy as np
from datasets.base import Window, rgb
from util.events import load_events
from util.common import runtime, prediction_args, setup, load_model, render_window, save_rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    runtime(p)
    prediction_args(p)
    p.add_argument("--image0", required=True)
    p.add_argument("--image1", required=True)
    p.add_argument("--events", nargs="+", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=1.0)
    p.add_argument("--times", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--output", type=Path, default=Path("predictions"))
    a = p.parse_args()
    if not a.start < a.end or any(not 0 < t < 1 for t in a.times):
        p.error("Check start/end and normalized times")
    setup(a)
    model = load_model(a)
    x, y = rgb(a.image0), rgb(a.image1)
    h, w = x.shape[-2:]
    paths = []
    for name in a.events:
        path = Path(name)
        paths.extend(sorted(path.glob("*.npz")) if path.is_dir() else [path])
    if not paths:
        p.error("Empty event path")
    rows = []
    for i, path in enumerate(paths):
        e = load_events([path], a.coordinate_scale if a.coordinate_scale is not None else 1.0, w, h)
        if len(e):
            if a.clock == "packet":
                lo, hi = e[0, 2], e[-1, 2]
                e[:, 2] = (i + ((e[:, 2] - lo) / (hi - lo) if hi > lo else 0.5)) / len(paths)
            else:
                e[:, 2] = e[:, 2] * a.event_time_scale / (a.end - a.start)
                e[:, 2] += i / len(paths) if a.clock == "relative" else -a.start / (a.end - a.start)
            if e[:, 2].min() < -1e-6 or e[:, 2].max() > 1 + 1e-6:
                p.error(
                    f"{path}: timestamps outside window. Set --start and --end in frame timestamp units"
                )
            e[:, 2] = e[:, 2].clip(0, 1)
        rows.append(e)
    window = Window(x, y, np.concatenate(rows), a.steps, a.motion_bins, a.voxel_bins)
    for i, (t, image) in enumerate(zip(a.times, render_window(model, window, a.times, a))):
        out = a.output / f"{i:03}_t{t:.6f}.png"
        save_rgb(image, out)
        print(out)


if __name__ == "__main__":
    main()
