"""HS-ERGB (TimeLens) loader with training, validation and test splits.

Layout:
  <root>/{close,far}/{training|train}/<scene>/{images_corrected,events_aligned}
  <root>/{close,far}/test/<scene>/{images_corrected,events_aligned}

images_corrected holds the frames (any zero-padded name width) and timestamp.txt;
some scenes hold more images than timestamps: timestamp.txt is authoritative and the
extra images are ignored. events_aligned holds one .npz per frame interval
(file i covers frames i -> i+1).
HS-ERGB has no validation folder: the val split is a held-out subset of the
training scenes, named as <group>/<scene>, e.g. close/waving_arms. The same
names are removed from the train split, so the two never overlap.
"""

from pathlib import Path

import numpy as np

from .base import InterpolationDataset, Scene, image_files

GROUPS = ("close", "far")
SPLIT_FOLDERS = {"train": ("training", "train"), "val": ("training", "train"), "test": ("test",)}


def load_scene(scene_dir, group):
    image_dir = scene_dir / "images_corrected"
    event_dir = scene_dir / "events_aligned"
    # 按文件名排序取帧，不依赖固定位数（000000.png 或 0000000000.png 都可以）
    images = image_files(image_dir)
    timestamps = np.loadtxt(image_dir / "timestamp.txt", ndmin=1)
    if (
        timestamps.ndim != 1
        or len(timestamps) < 3
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError(f"{scene_dir}: timestamp.txt must hold at least 3 increasing times")
    if len(images) < len(timestamps):
        raise ValueError(f"{scene_dir}: {len(images)} frames but {len(timestamps)} timestamps")
    # 有些场景的图像比时间戳多：以 timestamp.txt 为准，多出的图像忽略
    images = images[: len(timestamps)]
    events = sorted(event_dir.glob("*.npz"))
    if len(events) < len(images) - 1:
        raise ValueError(
            f"{scene_dir}: need one event file per frame interval "
            f"({len(images) - 1}), found {len(events)}"
        )
    # 第 i 个事件文件对应第 i→i+1 帧之间，和 BS-ERGB 一样按帧序号一一对应
    return Scene(f"{group}/{scene_dir.name}", images, events, np.arange(len(images), dtype=np.int64))


def split_folder(root, group, split):
    for name in SPLIT_FOLDERS[split]:
        folder = root / group / name
        if folder.is_dir():
            return folder
    raise FileNotFoundError(
        f"HS-ERGB {split} split needs one of {[str(root / group / n) for n in SPLIT_FOLDERS[split]]}"
    )


def scene_dirs(root, split):
    found = []
    for group in GROUPS:
        folder = split_folder(root, group, split)
        dirs = sorted(path.parent for path in folder.glob("*/images_corrected") if path.is_dir())
        if not dirs:
            raise FileNotFoundError(f"No HS-ERGB scenes under {folder}")
        found.extend((f"{group}/{path.name}", group, path) for path in dirs)
    return found


class HSERGBDataset(InterpolationDataset):
    def __init__(self, root, split="test", skips=(5, 7), coordinate_scale=1.0, val_scenes=(), **kwargs):
        if split not in SPLIT_FOLDERS:
            raise ValueError(f"HS-ERGB split must be one of {tuple(SPLIT_FOLDERS)}, got {split}")
        root = Path(root).expanduser().resolve()
        if not all((root / group).is_dir() for group in GROUPS):
            raise FileNotFoundError(f"HS-ERGB root must contain close/ and far/: {root}")
        held_out = set(val_scenes or ())
        candidates = scene_dirs(root, split)
        if split in ("train", "val"):
            unknown = held_out - {name for name, _, _ in candidates}
            if unknown:
                raise ValueError(f"Unknown HS-ERGB training scenes in val_scenes: {sorted(unknown)}")
        if split == "val":
            if not held_out:
                raise ValueError(
                    "HS-ERGB has no validation folder; pass --hsergb_val_scenes "
                    "(training scenes to hold out, e.g. close/waving_arms far/lake_09)"
                )
            candidates = [c for c in candidates if c[0] in held_out]
        elif split == "train":
            candidates = [c for c in candidates if c[0] not in held_out]
            if not candidates:
                raise ValueError("All HS-ERGB training scenes are held out for validation")
        scenes = [load_scene(path, group) for _, group, path in candidates]
        super().__init__(
            scenes, skips, training=split == "train", coordinate_scale=coordinate_scale, **kwargs
        )
        self.split = split
