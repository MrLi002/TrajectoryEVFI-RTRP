"""CPU regression tests. No network, pre-trained weights or real images required."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from datasets import get_dataset
from datasets.base import motion_voxel
from make_demo import make
from models.geometry import query, splat, scale_flow
from models.model import MyModel
from models.losses import objective
from train_model import parser
from util.common import render_window


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        make(cls.root, shape=(25, 35))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def args(self, stage="trajectory", dataset="bsergb"):
        return parser().parse_args(
            [
                "--data_root",
                str(self.root),
                "--stage",
                stage,
                "--save_dir",
                "unused",
                "--steps",
                "4",
                "--skips",
                "3",
                "--crop_size",
                "24",
                "--dataset",
                dataset,
            ]
        )

    def test_boundary(self):
        e = np.array([[0, 0, 0, 1], [0, 0, 1 / 16, 1], [0, 0, 1, 1]], float)
        x = motion_voxel(e, 16, 8, 4, 4)
        self.assertEqual(float(x.sum()), 3.0)
        self.assertEqual(x.sum((1, 2, 3)).nonzero().flatten().tolist(), [0, 1, 15])
        self.assertEqual(float(x[-1, -1, 0, 0]), 1.0)

    def test_geometry(self):
        u = torch.zeros(1, 2, 8, 9)
        u[:, 0] = 2
        y, cover = splat(-u, u)
        self.assertTrue((y[:, 0, :, 2:] == -2).all())
        self.assertTrue((cover[:, :, :, :2] == 0).all())
        self.assertTrue((scale_flow(u, (16, 18))[:, 0] == 4).all())
        nodes = torch.arange(17.0).view(1, 17, 1, 1, 1).expand(4, -1, -1, -1, -1)
        torch.testing.assert_close(
            query(nodes, torch.tensor([0.0, 0.3, 0.5, 1.0])).flatten(),
            torch.tensor([0.0, 4.8, 8.0, 16.0]),
        )

    def test_no_gt_read(self):
        import datasets.base as base

        for stage in ["endpoint", "selfsup"]:
            a = self.args(stage)
            ds = get_dataset(a).configure(a)
            with patch.object(base, "rgb", wraps=base.rgb) as read:
                batch = ds[0]
                names = [args.args[0].name for args in read.call_args_list]
            self.assertEqual(names, ["000000.png", "000004.png"])
            self.assertNotIn("target", batch)

    def test_other_layouts(self):
        src = self.root / "1_TEST" / "curve"
        for group in ("close", "far"):
            d = self.root / group / "test" / "curve"
            shutil.copytree(src / "images", d / "images_corrected")
            shutil.copy(src / "timestamp.txt", d / "images_corrected")
            shutil.copytree(src / "events", d / "events_aligned")
        a = self.args(dataset="hsergb")
        a.coordinate_scale = 32.0
        ds = get_dataset(a, "test").configure(a)
        self.assertEqual(len(ds), 6)
        self.assertAlmostEqual(float(ds[0]["time"]), 0.22, places=5)
        g = self.root / "gopro" / "test" / "curve"
        shutil.copytree(src / "images", g / "images")
        (g / "events_clean_8x_v2").mkdir()
        times = np.arange(33) / 1920
        np.savetxt(g / "timestamps_clean_8x_v2.txt", times)
        for j in range(32):
            np.savez(g / "events_clean_8x_v2" / f"{j:06}.npz", x=[1], y=[2], p=[1], t=[times[j]])
        a = self.args(dataset="gopro")
        a.data_root = str(g.parent.parent)
        ds = get_dataset(a, "test").configure(a)
        self.assertEqual(ds.scenes[0].boundaries.tolist(), [0, 8, 16, 24, 32])
        self.assertEqual(float(ds[0]["event_motion"].sum()), 32.0)

    def test_cache_and_padding(self):
        a = self.args()
        a.device = torch.device("cpu")
        a.pad_multiple = 8
        a.pad_mode = "replicate"
        ds = get_dataset(a, "test").configure(a)
        w = ds.window(ds.scenes[0], 0, 4)
        model = MyModel(steps=4).eval()
        with patch.object(model, "estimate_trajectory", wraps=model.estimate_trajectory) as call:
            frames = list(render_window(model, w, [0.22, 0.5, 0.78], a))
        self.assertEqual(call.call_count, 1)
        self.assertEqual(len(frames), 3)
        self.assertTrue(all(f.shape == (3, 25, 35) and torch.isfinite(f).all() for f in frames))

    def test_no_event_and_frozen_stage(self):
        a = self.args()
        batch = {k: v[None] for k, v in get_dataset(a).configure(a)[0].items()}
        model = MyModel(steps=4)
        model.set_stage("trajectory")
        batch["event_motion"].zero_()
        with torch.no_grad():
            out = model(batch)
        for d in (0, 1):
            nodes = out["tracks"][d][-1][0]
            u = out["endpoints"][d][-1][0]
            torch.testing.assert_close(nodes[:, 2], u * 0.5)
            torch.testing.assert_close(nodes[:, 4 if d == 0 else 0], u)
            torch.testing.assert_close(nodes[:, 0 if d == 0 else 4], torch.zeros_like(u))
        batch["event_motion"].normal_()
        out = model(batch)
        loss, _ = objective("trajectory", out, batch)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.endpoint.parameters()))
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.motion.parameters())
        )
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
