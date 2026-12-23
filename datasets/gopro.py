import numpy as np
from .base import InterpolationDataset, discover_scenes


class GOPRODataset(InterpolationDataset):
    def __init__(
        self,
        root,
        skips=(7, 15, 23, 31),
        training=True,
        coordinate_scale=1.0,
        image_fps=240.0,
        time_origin=0.0,
        **kwargs,
    ):
        if image_fps <= 0:
            raise ValueError("image_fps must be positive")

        def boundaries(scene, images, events):
            manifest = scene / "timestamps_clean_8x_v2.txt"
            if not manifest.is_file():
                raise FileNotFoundError(f"Missing GoPro event timeline: {manifest}")
            timeline = np.loadtxt(manifest, dtype=np.float64, ndmin=1)
            if timeline.ndim != 1 or np.any(~np.isfinite(timeline)) or np.any(np.diff(timeline) <= 0):
                raise ValueError(f"{manifest}: expected one ascending timestamp per line")
            if len(timeline) not in (len(events), len(events) + 1):
                raise ValueError(f"{manifest}: expected event_count or event_count+1 timestamps")
            image_manifest = scene / "image_timestamps.txt"
            times = (
                np.loadtxt(image_manifest, dtype=np.float64, ndmin=1)
                if image_manifest.exists()
                else np.arange(len(images)) / image_fps + time_origin
            )
            if times.shape != (len(images),) or np.any(np.diff(times) <= 0):
                raise ValueError(
                    f"{scene}: image timestamps must match the image count and be ascending"
                )
            idx = np.searchsorted(timeline, times)
            idx = np.clip(idx, 0, len(timeline) - 1)
            prev = np.maximum(idx - 1, 0)
            idx = np.where(np.abs(timeline[prev] - times) < np.abs(timeline[idx] - times), prev, idx)
            if np.max(np.abs(timeline[idx] - times)) > max(1e-7, 1e-5 / image_fps):
                raise ValueError(
                    f"{scene}: image times do not align with event timeline; check --image_fps, --time_origin or image_timestamps.txt"
                )
            if np.any(np.diff(idx) <= 0) or idx[-1] > len(events):
                raise ValueError(f"{scene}: invalid image-to-event interval mapping")
            return idx

        scenes = discover_scenes(root, "images", "events", boundaries)
        super().__init__(scenes, skips, training, coordinate_scale=coordinate_scale, **kwargs)
