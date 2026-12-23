"""Evaluate all intermediate frames with one motion estimate per window."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from skimage.metrics import structural_similarity
from datasets import get_dataset
from datasets.base import rgb
from util.common import dataset_args, prediction_args, setup, load_model, render_window, save_rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    dataset_args(p)
    prediction_args(p)
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--eval_stride", type=int, default=0, help="0 means stride=skip for each skip")
    p.add_argument("--save_root", type=Path, default=Path("eval"))
    p.add_argument("--save_pred", action="store_true")
    p.add_argument("--max_windows", type=int, default=0)
    a = p.parse_args()
    if a.eval_stride < 0:
        p.error("stride must be non-negative")
    setup(a)
    model = load_model(a)
    ds = get_dataset(a, a.split).configure(a)
    a.save_root.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(lambda: defaultdict(list))
    windows = 0
    start_time = time.perf_counter()
    with (a.save_root / "frames.jsonl").open("w", encoding="utf8") as f:
        for scene_id, skip, starts in ds.groups:
            scene = ds.scenes[scene_id]
            for start in starts:
                end = start + skip + 1
                w = ds.window(scene, start, end)
                times = [ds.target_time(scene, start, j, end) for j in range(start + 1, end)]
                for j, pred in enumerate(render_window(model, w, times, a), start + 1):
                    target = rgb(scene.images[j]).permute(1, 2, 0).numpy()
                    arr = pred.cpu().permute(1, 2, 0).numpy()
                    mse = float(np.mean((arr - target) ** 2))
                    psnr = -10 * math.log10(max(mse, 1e-15))
                    ssim = float(structural_similarity(target, arr, data_range=1.0, channel_axis=-1))
                    if not math.isfinite(psnr + ssim):
                        raise FloatingPointError(scene.name)
                    stats[skip][scene.name].append((psnr, ssim))
                    row = dict(
                        scene=scene.name,
                        skip=skip,
                        start=start,
                        end=end,
                        index=j,
                        time=times[j - start - 1],
                        psnr=psnr,
                        ssim=ssim,
                    )
                    print(json.dumps(row), file=f)
                    if a.save_pred:
                        save_rgb(
                            pred,
                            a.save_root
                            / f"skip={skip}"
                            / scene.name
                            / f"{start:06}_{j:06}_{end:06}.png",
                        )
                windows += 1
                if a.max_windows and windows >= a.max_windows:
                    break
            if a.max_windows and windows >= a.max_windows:
                break

    def mean(rows):
        x, y = np.mean(rows, axis=0)
        return dict(frames=len(rows), psnr=float(x), ssim=float(y))

    result = {}
    for skip, scenes in sorted(stats.items()):
        by_scene = {name: mean(rows) for name, rows in scenes.items()}
        avg = mean([pair for rows in scenes.values() for pair in rows])
        for name, metrics in [*by_scene.items(), ("ALL", avg)]:
            print(
                f"Skip {skip} | scene={name} | frames={metrics['frames']} | "
                f"PSNR={metrics['psnr']:.4f} dB | SSIM={metrics['ssim']:.6f}"
            )
        result[skip] = dict(frame_mean=avg, by_scene=by_scene, stride=a.eval_stride or skip)
    data = dict(
        windows=windows,
        seconds=time.perf_counter() - start_time,
        skips=result,
        options={k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(a).items()},
    )
    if a.device.type == "cuda":
        data["peak_MiB"] = torch.cuda.max_memory_allocated(a.device) / 2**20
    (a.save_root / "metrics.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
