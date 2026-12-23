"""Portable launcher. Each stage has its own optimizer and learning rate schedule."""

import argparse
import subprocess
import sys
from pathlib import Path
from util.common import checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--data_root", required=True)
    p.add_argument("--dataset", choices=["bsergb", "hsergb", "gopro"], default="bsergb")
    p.add_argument("--save_dir", required=True, type=Path)
    p.add_argument("--endpoint_epochs", default=40, type=int)
    p.add_argument("--motion_epochs", default=40, type=int)
    p.add_argument("--synthesis_epochs", default=40, type=int)
    p.add_argument("--joint_epochs", default=0, type=int)
    p.add_argument("--motion_mode", choices=["trajectory", "selfsup"], default="trajectory")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--joint_lr", type=float, default=1e-5)
    p.add_argument("--synthesis_weights")
    a, extra = p.parse_known_args()
    disallowed = {"--stage", "--epoch", "--weights_path", "--resume", "--stop_after"}
    if any(x.split("=")[0] in disallowed for x in extra):
        p.error("For a manual stage, use train_model.py")
    if min(a.endpoint_epochs, a.motion_epochs, a.synthesis_epochs) < 1 or a.joint_epochs < 0:
        p.error("Invalid stage lengths")
    stages = [
        ("endpoint", a.endpoint_epochs),
        (a.motion_mode, a.motion_epochs),
        ("synthesis", a.synthesis_epochs),
        ("joint", a.joint_epochs),
    ]
    a.save_dir.mkdir(parents=True, exist_ok=True)
    mode_file = a.save_dir / "motion_mode.txt"
    if mode_file.exists() and mode_file.read_text().strip() != a.motion_mode:
        p.error("Use a separate save_dir for different motion training modes")
    mode_file.write_text(a.motion_mode)
    previous = None
    for stage, n in stages:
        if not n:
            continue
        folder = a.save_dir / stage
        last = folder / "last.pth"
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("train_model.py")),
            "--dataset",
            a.dataset,
            "--data_root",
            a.data_root,
            "--save_dir",
            str(folder),
            "--stage",
            stage,
            "--epoch",
            str(n),
            "--lr",
            str(a.joint_lr if stage == "joint" else a.lr),
            *extra,
        ]
        if last.exists():
            cmd.extend(["--resume", str(last)])
        else:
            if previous:
                cmd.extend(["--weights_path", str(previous)])
            if stage == "synthesis" and a.synthesis_weights:
                cmd.extend(["--synthesis_weights", a.synthesis_weights])
        print(f"=== {stage} ===", flush=True)
        subprocess.run(cmd, check=True)
        if checkpoint(last)["epoch"] != n - 1:
            raise RuntimeError(f"Incomplete stage: {stage}")
        previous = last
    print("Final checkpoint:", previous)


if __name__ == "__main__":
    main()
