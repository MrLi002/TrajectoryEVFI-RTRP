from pathlib import Path
from .bsergb import BSERGBDataset
from .gopro import GOPRODataset
from .hsergb import HSERGBDataset


def resolve_root(root, dataset, split):
    """Accept either a dataset root or an explicit split/scene folder."""
    root = Path(root).expanduser().resolve()
    names = {
        "bsergb": {"train": "3_TRAINING", "val": "2_VALIDATION", "test": "1_TEST"},
        "gopro": {"train": "train", "val": "val", "test": "test"},
    }
    candidate = root / names[dataset][split]
    selected = candidate if candidate.is_dir() else root
    if split == "train" and any(
        d.lower() in {"test", "val", "1_test", "2_validation", "validation"} for d in selected.parts
    ):
        raise ValueError(f"Refusing training under a test or validation path: {selected}")
    if (
        split == "train"
        and selected == root
        and any((root / n).is_dir() for n in names[dataset].values())
    ):
        raise ValueError(f"Missing training split {candidate}")
    if not selected.is_dir():
        raise FileNotFoundError(selected)
    # Prevent accidentally passing a known validation/test folder for training.
    if split == "train" and selected.name in ("1_TEST", "2_VALIDATION", "test", "val", "validation"):
        raise ValueError(f"Training root points to a validation/test folder: {selected}")
    if (
        split != "train"
        and selected == root
        and not (root / "images").is_dir()
        and not (root / "imgs").is_dir()
    ):
        if any((root / name).is_dir() for name in names[dataset].values()):
            raise FileNotFoundError(
                f"Missing {split} split {candidate}; pass an explicit separate --val_root/--test_root"
            )
    return selected


def get_dataset(args, split="train", root=None):
    if root is None:
        root = args.data_root

    if args.dataset == "hsergb":
        # root 是含 close/ 和 far/ 的 HS-ERGB 根目录；train/val 读 training，test 读 test
        coordinate_scale = args.coordinate_scale
        if coordinate_scale is None:
            coordinate_scale = 1.0
        return HSERGBDataset(
            root,
            split=split,
            skips=args.skips or (5, 7),
            coordinate_scale=coordinate_scale,
            crop_size=args.crop_size,
            voxel_bins=args.voxel_bins,
            seed=args.seed,
            all_targets=getattr(args, "all_train_targets", False),
            eval_stride=getattr(args, "eval_stride", 0),
            val_scenes=getattr(args, "hsergb_val_scenes", None) or (),
        )
    selected = resolve_root(root, args.dataset, split)
    cls = BSERGBDataset if args.dataset == "bsergb" else GOPRODataset
    skips = args.skips or ([1, 3] if args.dataset == "bsergb" else [7, 15])
    coordinate_scale = args.coordinate_scale
    if coordinate_scale is None:
        coordinate_scale = 32.0 if args.dataset == "bsergb" else 1.0
    kwargs = dict(
        skips=skips,
        training=split == "train",
        crop_size=args.crop_size,
        voxel_bins=args.voxel_bins,
        coordinate_scale=coordinate_scale,
        seed=args.seed,
        all_targets=getattr(args, "all_train_targets", False),
        eval_stride=getattr(args, "eval_stride", 0),
    )
    if args.dataset == "gopro":
        kwargs.update(image_fps=args.image_fps, time_origin=args.time_origin)
    if args.dataset == "bsergb":
        mode = getattr(args, "skip_bad_frames", "none")
        kwargs["skip_bad_frames"] = mode == "all" or (mode == "train" and split == "train")
    return cls(selected, **kwargs)
