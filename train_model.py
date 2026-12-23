"""Stage-local training and epoch-boundary resume."""

import argparse
import json
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets import get_dataset
from models.model import MyModel
from models.losses import objective
from util.common import dataset_args, setup, config_from_args, checkpoint, transfer_legacy


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    dataset_args(p)
    p.add_argument(
        "--stage", choices=["endpoint", "trajectory", "selfsup", "synthesis", "joint"], required=True
    )
    p.add_argument("--save_dir", required=True, type=Path)
    p.add_argument("--epoch", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eta_min", type=float, default=1e-7)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_worker", type=int, default=0)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--motion_bins", type=int, default=8)
    p.add_argument("--voxel_bins", type=int, default=16)
    p.add_argument("--all_train_targets", action="store_true")
    p.add_argument("--max_batches", type=int, default=0)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument(
        "--stop_after",
        type=int,
        default=0,
        help="Stop after this many epochs, keeping the original schedule",
    )
    p.add_argument("--synthesis_weights", help="Optional legacy Synthesis weights for compatible layers")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--weights_path")
    group.add_argument("--resume")
    return p


def atomic_save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def main(a):
    setup(a)
    if a.epoch < 1 or a.lr <= 0 or not 0 <= a.eta_min <= a.lr or a.max_batches < 0:
        raise ValueError("Invalid training schedule")
    if a.resume and a.synthesis_weights:
        raise ValueError("Cannot migrate old weights during resume")
    if not a.resume and (a.save_dir / "last.pth").exists():
        raise FileExistsError("Use --resume or a new save_dir")
    torch.manual_seed(a.seed)
    cfg = config_from_args(a)
    model = MyModel(**cfg)
    signature = {
        key: v
        for key, v in vars(a).items()
        if key
        not in (
            "resume",
            "weights_path",
            "save_dir",
            "device",
            "num_worker",
            "save_every",
            "threads",
            "synthesis_weights",
            "stop_after",
        )
    }
    signature["data_root"] = str(Path(a.data_root).resolve())
    state = None
    if a.resume or a.weights_path:
        state = checkpoint(a.resume or a.weights_path)
        if state["config"] != cfg:
            raise ValueError("Network settings differ from checkpoint")
        if a.resume and state["signature"] != signature:
            diff = [k for k, v in signature.items() if state["signature"].get(k) != v]
            raise ValueError(f"Changed resume settings: {diff}")
        if not a.resume and a.stage == "synthesis" and state["stage"] == "endpoint":
            raise ValueError("Train the trajectory module first")
        model.load_state_dict(state["model"])
    elif a.stage not in ("endpoint", "joint"):
        raise ValueError("A frozen stage requires --weights_path or --resume")
    a.save_dir.mkdir(parents=True, exist_ok=True)
    if a.synthesis_weights:
        report = transfer_legacy(model, a.synthesis_weights)
        (a.save_dir / "migration.json").write_text(json.dumps(report, indent=2))
    model.set_stage(a.stage)
    model.to(a.device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch, eta_min=a.eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=a.device.type == "cuda")
    start, step = 0, 0
    if a.resume:
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        if state["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
        start, step = state["epoch"] + 1, state["global_step"]
        torch.set_rng_state(state["rng"])
        if a.device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    del state
    ds = get_dataset(a, "train").configure(a)
    (a.save_dir / "settings.json").write_text(
        json.dumps(signature, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(
        "stage",
        a.stage,
        "samples",
        len(ds),
        "trainable",
        sum(p.numel() for p in params),
        "start_epoch",
        start,
    )
    for epoch in range(start, min(a.stop_after or a.epoch, a.epoch)):
        ds.set_epoch(epoch)
        gen = torch.Generator().manual_seed(a.seed + epoch)
        loader = DataLoader(
            ds,
            batch_size=a.batch_size,
            shuffle=True,
            num_workers=a.num_worker,
            pin_memory=a.device.type == "cuda",
            generator=gen,
        )
        total = min(a.max_batches or len(loader), len(loader))
        sums, count = {}, 0
        lr = opt.param_groups[0]["lr"]
        bar = tqdm(total=total, desc=f"{a.stage} {epoch}/{a.epoch - 1}")
        for n, batch in enumerate(loader):
            batch = {k: v.to(a.device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(a.device.type, enabled=a.device.type == "cuda"):
                out = model(batch)
            loss, terms = objective(a.stage, out, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=a.device.type != "cuda")
            scaler.step(opt)
            scaler.update()
            step += 1
            bs = batch["image_input0"].size(0)
            count += bs
            for k, v in dict(terms, loss=loss).items():
                sums[k] = sums.get(k, 0.0) + float(v.detach()) * bs
            bar.update(1)
            bar.set_postfix(loss=sums["loss"] / count, lr=lr)
            del out, loss, terms, batch
            if n + 1 >= total:
                break
        bar.close()
        schedule.step()
        rec = dict(
            epoch=epoch,
            stage=a.stage,
            global_step=step,
            lr=lr,
            samples=count,
            **{k: v / count for k, v in sums.items()},
        )
        if a.device.type == "cuda":
            rec["peak_MiB"] = torch.cuda.max_memory_allocated(a.device) / 2**20
            torch.cuda.reset_peak_memory_stats(a.device)
        print(rec, flush=True)
        saved = dict(
            config=cfg,
            signature=signature,
            epoch=epoch,
            stage=a.stage,
            global_step=step,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=schedule.state_dict(),
            scaler=scaler.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if a.device.type == "cuda" else [],
        )
        atomic_save(saved, a.save_dir / "last.pth")
        if a.save_every and (epoch + 1) % a.save_every == 0:
            atomic_save(saved, a.save_dir / f"epoch{epoch}.pth")
        with (a.save_dir / "train.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(rec), file=f)


if __name__ == "__main__":
    main(parser().parse_args())
