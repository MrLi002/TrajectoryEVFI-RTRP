"""Shared CLI, checkpoint loading and window-based inference."""

from pathlib import Path
import torch
from torch.nn import functional as F
from models.model import MyModel


def runtime(p):
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--clock", choices=["absolute", "relative", "packet"], default="absolute")
    p.add_argument("--event_time_scale", type=float, default=1.0)
    p.add_argument("--coordinate_scale", type=float, default=None)


def dataset_args(p):
    runtime(p)
    p.add_argument("--data_root", required=True)
    p.add_argument("--dataset", choices=("bsergb", "hsergb", "gopro"), default="bsergb")
    p.add_argument("--skips", type=int, nargs="+")
    p.add_argument("--skip_bad_frames", choices=["none", "train", "all"], default="none")
    p.add_argument("--crop_size", default=256, type=int)
    p.add_argument("--image_fps", type=float, default=240)
    p.add_argument("--time_origin", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--hsergb_val_scenes", nargs="*", default=[])


def prediction_args(p):
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pad_mode", choices=["zeros", "replicate"], default="zeros")
    p.add_argument("--pad_multiple", type=int, choices=[8, 16, 32, 64], default=64)


def config_from_args(a):
    return dict(steps=a.steps, motion_bins=a.motion_bins, voxel_bins=a.voxel_bins)


def architecture(cfg):
    """Read old default-architecture checkpoints without enabling legacy modes."""
    cfg = dict(cfg)
    old = dict(
        trajectory_mode="aligned",
        propagate=True,
        native_flows=True,
        synth_head="blend",
        flow_aux=True,
        occ_cues=True,
    )
    for name, expected in old.items():
        if cfg.pop(name, expected) != expected:
            raise ValueError(f"Checkpoint used an incompatible ablation: {name}")
    return cfg


def setup(a):
    torch.set_num_threads(a.threads)
    a.device = torch.device(a.device)
    if a.event_time_scale <= 0:
        raise ValueError("Check event_time_scale")


def checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in data and "signature" in data and "stage" in data:
        if "endpoint.enhance.0.position_gain" not in data.get("model", {}):
            raise ValueError(
                "Pre-RTRP checkpoint. Start in a new save_dir. Use --synthesis_weights for compatible synthesis layers."
            )
        data["config"] = architecture(data["config"])
        for k in (
            "chunk",
            "amp",
            "synth_head",
            "no_flow_aux",
            "no_occ_cues",
            "trajectory_mode",
            "no_residual_pyramid",
            "downsample_flow",
        ):
            data["signature"].pop(k, None)
    return data


def load_model(a):
    ck = checkpoint(a.checkpoint)
    if ck["stage"] not in ("synthesis", "joint"):
        raise ValueError("Image prediction requires synthesis or joint weights")
    cfg = ck["config"]
    model = MyModel(**cfg)
    model.load_state_dict(ck["model"])
    for key in ("steps", "motion_bins", "voxel_bins"):
        setattr(a, key, cfg[key])
    return model.to(a.device).eval()


def transfer_legacy(model, path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    weights = ck.get("model", ck.get("state_dict", ck.get("model_state_dict", ck)))
    dst = model.state_dict()
    matched = {}
    skipped = []
    for name, v in weights.items():
        k = name.removeprefix("module.")
        if (
            k.startswith(("encoder_f.", "encoder_e.", "heads.", "transformer."))
            and not k.startswith("transformer.aux_inject.")
            and k in dst
            and v.shape == dst[k].shape
        ):
            matched[k] = v
        else:
            skipped.append(k)
    if not matched:
        raise ValueError("No compatible Synthesis parameters")
    model.load_state_dict(matched, strict=False)
    print(f"Migrated {len(matched)} compatible tensors. Skipped {len(skipped)} others.")
    return dict(loaded=sorted(matched), skipped=skipped)


def save_rgb(frame, path):
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    arr = frame.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(arr).save(path)


def prepare_window(window, a, motion=True):
    """Share exactly the same padding and source mask across both evaluators."""
    h, w = window.first.shape[-2:]
    m = a.pad_multiple
    padding = (0, max(16, ((w + m - 1) // m) * m) - w, 0, max(16, ((h + m - 1) // m) * m) - h)

    def batch(d):
        result = {}
        for key, value in d.items():
            x = value[None].to(a.device)
            if x.ndim >= 4:
                mode = (
                    "replicate"
                    if key.startswith("image_") and a.pad_mode == "replicate"
                    else "constant"
                )
                x = F.pad(x, padding, mode=mode)
            result[key] = x
        return result

    shared = batch(window.inputs(motion))
    shared["source_validity"] = F.pad(torch.ones(1, 1, h, w, device=a.device), padding)
    return shared, batch


def render_window(model, window, times, a):
    # Cache trajectories on device, generate only one query's synthesis inputs.
    h, w = window.first.shape[-2:]
    with torch.inference_mode(), torch.autocast(a.device.type, enabled=a.device.type == "cuda"):
        shared, batch = prepare_window(window, a)
        state = model.estimate_trajectory(shared)
        del shared["event_motion"]
        shared["_frame_features"] = model.encode_pair(shared["image_input0"], shared["image_input1"])
    for time in times:
        with torch.inference_mode(), torch.autocast(a.device.type, enabled=a.device.type == "cuda"):
            result = model.render_at_time({**shared, **batch(window.at(time))}, state)
            frame = result["interp_out"][0][0, :, :h, :w].float().clamp(0, 1)
            del result
        yield frame
