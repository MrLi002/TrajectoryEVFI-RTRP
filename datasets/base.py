"""Window-level motion, target-specific synthesis events and aligned crops."""

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from util.events import load_events, crop_events, to_voxel_grid


@dataclass
class Scene:
    name: str
    images: list
    events: list
    boundaries: np.ndarray


def image_files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def discover_scenes(root, image_folder, event_folder, boundary_builder):
    root = Path(root).expanduser().resolve()
    candidates = (
        [root] if (root / image_folder).is_dir() else sorted(p for p in root.iterdir() if p.is_dir())
    )
    result = []
    for scene in candidates:
        if not (scene / image_folder).is_dir():
            continue
        images = image_files(scene / image_folder)
        folder = scene / event_folder
        if (scene / "events_clean_8x_v2").is_dir() and (scene / "timestamps_clean_8x_v2.txt").exists():
            folder = scene / "events_clean_8x_v2"
        events = sorted(folder.glob("*.npz"))
        if len(images) < 3:
            continue
        boundaries = boundary_builder(scene, images, events)
        result.append(Scene(scene.name, images, events, boundaries))
    if not result:
        raise ValueError(f"No scenes with at least 3 images found under {root}")
    return result


class InterpolationDataset(Dataset):
    def __init__(
        self,
        scenes,
        skips,
        training,
        crop_size=256,
        voxel_bins=16,
        coordinate_scale=1.0,
        seed=1234,
        all_targets=False,
        eval_stride=0,
        bad_frames=None,
    ):
        self.scenes = scenes
        self.training = training
        self.crop_size = crop_size
        self.voxel_bins = voxel_bins
        self.coordinate_scale = coordinate_scale
        self.seed, self.epoch = seed, 0
        self.skips = tuple(int(s) for s in skips)
        if not self.skips or min(self.skips) < 1 or len(set(self.skips)) != len(self.skips):
            raise ValueError("skips must be unique positive skipped-frame counts")
        self.all_targets = all_targets or not training
        self.groups, self.cumulative = [], [0]
        bad_frames = bad_frames or {}
        self.dropped_windows = 0
        self.dropped_samples = 0
        for scene_idx, scene in enumerate(scenes):
            excluded = set(bad_frames.get(scene.name, ()))
            for skip in self.skips:
                gap = skip + 1
                stride = 1 if training else (eval_stride or skip)
                starts = range(0, len(scene.images) - gap, stride)
                targets_per_window = skip if self.all_targets else 1
                if excluded:
                    kept = [s for s in starts if excluded.isdisjoint(range(s, s + gap + 1))]
                    dropped = len(starts) - len(kept)
                    self.dropped_windows += dropped
                    self.dropped_samples += dropped * targets_per_window
                    starts = kept
                count = len(starts) * targets_per_window
                if count:
                    self.groups.append((scene_idx, skip, starts))
                    self.cumulative.append(self.cumulative[-1] + count)
        if not self.groups:
            raise ValueError("No valid frame windows; reduce skips or check the image folders")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.cumulative[-1]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index)]))
        group = bisect_right(self.cumulative, index) - 1
        scene_idx, skip, starts = self.groups[group]
        local = index - self.cumulative[group]
        target_count = skip if self.all_targets else 1
        start = starts[local // target_count]
        offset = local % target_count + 1 if self.all_targets else int(rng.integers(1, skip + 1))
        middle, end = start + offset, start + skip + 1
        s = self.scenes[scene_idx]
        window = self.window(s, start, end, rng if self.training else None)
        sample = window.inputs(self.stage != "endpoint")
        if self.stage != "endpoint":
            sample.update(window.at(self.target_time(s, start, middle, end)))
        if self.stage not in ("endpoint", "selfsup"):
            sample["target"] = rgb(s.images[middle], window.crop)
        if self.training:
            for dim in (-2, -1):
                if rng.random() < 0.5:
                    sample = {k: v.flip(dim) if v.ndim >= 3 else v for k, v in sample.items()}
        return sample

    def configure(self, args):
        self.stage = getattr(args, "stage", "synthesis")
        self.steps, self.motion_bins = args.steps, args.motion_bins
        self.clock = args.clock
        self.time_scale = args.event_time_scale
        for s in self.scenes:
            path = s.images[0].parent
            manifest = path.parent / "timestamps_clean_8x_v2.txt"
            if args.dataset == "gopro":
                s.times = np.loadtxt(manifest, dtype=np.float64, ndmin=1)
            else:
                candidates = [
                    path / "timestamp.txt",
                    path.parent / "timestamp.txt",
                    path / "timestamps.txt",
                    path.parent / "timestamps.txt",
                ]
                file = next((f for f in candidates if f.exists()), None)
                if file is None and self.clock != "packet" and self.stage != "endpoint":
                    raise FileNotFoundError(
                        f"{path}: missing timestamp.txt. Use --clock packet only for equal intervals."
                    )
                s.times = (
                    np.arange(len(s.images), dtype=float) if file is None else np.loadtxt(file, ndmin=1)
                )
            if (
                s.times.ndim != 1
                or len(s.times) <= max(s.boundaries)
                or not np.isfinite(s.times).all()
                or np.any(np.diff(s.times) <= 0)
            ):
                raise ValueError(f"Invalid or missing frame timestamps for {path}")
        return self

    @staticmethod
    def target_time(s, i, j, k):
        a, b, c = s.times[s.boundaries[[i, j, k]]]
        return float((b - a) / (c - a))

    def window(self, s, start, end, rng=None):
        with Image.open(s.images[start]) as im:
            w, h = im.size
        crop = None
        if rng is not None:
            n = self.crop_size
            if n < 16 or n % 8 or n > min(h, w):
                raise ValueError(f"Invalid crop {n} for {h}x{w}")
            crop = (int(rng.integers(h - n + 1)), int(rng.integers(w - n + 1)), n, n)
        a, c = s.boundaries[[start, end]]
        rows = []
        if self.stage != "endpoint":
            for j in range(a, c):
                e = load_events([s.events[j]], self.coordinate_scale, w, h)
                if len(e) == 0:
                    continue
                left, right = s.times[j : j + 2]
                if self.clock == "packet":
                    # Approximate event times only when explicitly requested.
                    lo, hi = e[0, 2], e[-1, 2]
                    frac = (e[:, 2] - lo) / (hi - lo) if hi > lo else 0.5
                    times = left + (right - left) * frac
                else:
                    times = e[:, 2] * self.time_scale
                    if self.clock == "relative":
                        times += left
                    tol = max(1e-9, (right - left) * 0.002)
                    if times.min() < left - tol or times.max() > right + tol:
                        raise ValueError(
                            f"{s.events[j]} event times [{times.min()},{times.max()}] outside "
                            f"[{left},{right}]. Check --clock / --event_time_scale and frame indexing."
                        )
                e[:, 2] = (np.clip(times, left, right) - s.times[a]) / (s.times[c] - s.times[a])
                rows.append(crop_events(e, *crop) if crop else e)
        events = np.concatenate(rows) if rows else np.empty((0, 4))
        return Window(
            rgb(s.images[start], crop),
            rgb(s.images[end], crop),
            events,
            self.steps,
            self.motion_bins,
            self.voxel_bins,
            crop,
        )


def rgb(path, crop=None):
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    if crop is not None:
        y, x, h, w = crop
        arr = arr[y : y + h, x : x + w]
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255


def motion_voxel(e, steps, bins, h, w):
    # Half-open segments. The final segment owns t=1.
    j = np.minimum((e[:, 2] * steps).astype(np.int64), steps - 1)
    return torch.from_numpy(
        np.stack(
            [to_voxel_grid(e[j == k], bins, h, w, (k / steps, (k + 1) / steps)) for k in range(steps)]
        )
    )


@dataclass
class Window:
    first: torch.Tensor
    last: torch.Tensor
    events: np.ndarray
    steps: int
    motion_bins: int
    voxel_bins: int
    crop: object = None

    def inputs(self, motion=True):
        if self.first.shape != self.last.shape:
            raise ValueError("Endpoint images differ in size")
        d = dict(image_input0=self.first, image_input1=self.last)
        if motion:
            d["event_motion"] = motion_voxel(
                self.events, self.steps, self.motion_bins, *self.first.shape[-2:]
            )
        return d

    def at(self, t):
        if not 0 < t < 1:
            raise ValueError("Render times must be strictly inside (0,1)")
        e = self.events
        mask = e[:, 2] < t

        def voxel(events, bounds):
            return torch.from_numpy(
                to_voxel_grid(events, self.voxel_bins, *self.first.shape[-2:], bounds)
            )

        return dict(
            time=torch.tensor(t, dtype=torch.float32),
            event_input_0t=voxel(e[mask], (0, t)),
            event_input_t1=voxel(e[~mask], (t, 1)),
        )
