import numpy as np
from .base import InterpolationDataset, discover_scenes


def _boundaries(scene, images, events):
    if len(events) < len(images) - 1:
        raise ValueError(f"{scene}: need at least image_count-1 event files, got {len(events)}")
    return np.arange(len(images), dtype=np.int64)


OFAF_SKIP_INDS = {
    "basket_09": (31, 32, 33, 34),
    "may29_rooftop_handheld_02": (17, 70),
    "may29_rooftop_handheld_03": (306,),
    "may29_rooftop_handheld_05": (21,),
}


class BSERGBDataset(InterpolationDataset):
    def __init__(
        self, root, skips=(1, 3), training=True, coordinate_scale=32.0, skip_bad_frames=False, **kwargs
    ):
        scenes = discover_scenes(root, "images", "events", _boundaries)
        bad_frames = {}
        if skip_bad_frames:
            for scene in scenes:
                if scene.name not in OFAF_SKIP_INDS:
                    continue
                # OF-AF indexes only sorted .png files. Map back to this loader's image positions.
                png_positions = [i for i, image in enumerate(scene.images) if image.suffix == ".png"]
                bad_frames[scene.name] = {
                    png_positions[i] for i in OFAF_SKIP_INDS[scene.name] if i < len(png_positions)
                }
        super().__init__(
            scenes, skips, training, coordinate_scale=coordinate_scale, bad_frames=bad_frames, **kwargs
        )
        if skip_bad_frames:
            print(
                f"BS-ERGB: excluded {self.dropped_windows} windows "
                f"({self.dropped_samples} samples) using OF-AF indices",
                flush=True,
            )
