"""Deterministic curved motion, irregular frame timestamps and sparse signed events."""

from pathlib import Path
import argparse
import numpy as np
from PIL import Image


def make(root, shape=(32, 40)):
    h, w = shape
    y, x = np.mgrid[:h, :w]

    def frame(t):
        cx = w * (0.25 + 0.5 * t * t)
        cy = h * (0.35 + 0.3 * np.sin(t * np.pi))
        mask = (x - cx) ** 2 + (y - cy) ** 2 < (0.16 * h) ** 2
        bg = (20 + ((x * 3 + y) % 25)).astype("uint8")
        return np.where(
            mask[:, :, None], np.array([245, 180, 90], dtype="uint8"), np.repeat(bg[:, :, None], 3, 2)
        )

    times = np.array([0.0, 0.22, 0.50, 0.78, 1.0])
    for split in ["3_TRAINING", "1_TEST"]:
        d = Path(root) / split / "curve"
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "events").mkdir(exist_ok=True)
        np.savetxt(d / "timestamp.txt", times)
        for i, t in enumerate(times):
            Image.fromarray(frame(t)).save(d / "images" / f"{i:06}.png")
        for i, (a, b) in enumerate(zip(times, times[1:])):
            prev = frame(a)
            rows = []
            for t in np.linspace(a, b, 17)[1:]:
                curr = frame(t)
                delta = curr[:, :, 0].astype(float) - prev[:, :, 0]
                iy, ix = np.where(abs(delta) > 50)
                rows.append(np.stack((ix * 32, iy * 32, np.full(len(ix), t), np.sign(delta[iy, ix])), 1))
                prev = curr
            np.savez(d / "events" / f"{i:06}.npz", **dict(zip("xytp", np.concatenate(rows).T)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="demo")
    make(p.parse_args().root)
