"""Reference checks for spatial tiling, opposite time order and grouped recurrence."""

import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from models import endpoint_flow
from models.geometry import grid
from models.model import MyModel
from models.trajectory import TrajectoryLevel
from util.common import architecture


class ParallelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(109)

    def test_transpose_across_tiles(self):
        # 1088 queries > 1024. The last tile contains padding, not a full row block.
        b, h, w = 1, 32, 34
        a, c = [torch.randn(b, 8, h, w, requires_grad=True) for _ in range(2)]
        mask = torch.ones(b, 1, h, w)
        mask[:, :, :, -2:] = 0
        mask[:, :, -2:] = 0
        with patch.object(endpoint_flow, "_tile", wraps=endpoint_flow._tile) as calls:
            flow, peak = endpoint_flow.global_match(a, c, 0.07, mask)
        self.assertEqual(calls.call_count, 2)
        xy = grid(a).flatten(2).transpose(1, 2)
        x, y = [F.normalize(f, dim=1).flatten(2) for f in (a, c)]
        scores = torch.bmm(x.transpose(1, 2), y) / 0.07
        probs = torch.cat(
            [
                s.masked_fill(mask.flatten(2) < 0.5, -1e4).softmax(-1)
                for s in (scores, scores.transpose(1, 2))
            ]
        )
        ref = (torch.bmm(probs, xy.repeat(2, 1, 1)) - xy).transpose(1, 2).reshape_as(flow)
        torch.testing.assert_close(flow, ref, atol=4e-5, rtol=1e-5)
        refpeak = probs.amax(-1).reshape_as(peak)
        torch.testing.assert_close(peak, refpeak, atol=2e-6, rtol=1e-5)

        def grad(v, p):
            return torch.autograd.grad(v.square().mean() + p.mean(), (a, c))

        for g, r in zip(grad(flow, peak), grad(ref, refpeak)):
            torch.testing.assert_close(g, r, atol=2e-5, rtol=0.001)

    def test_two_gru_directions(self):
        layer = TrajectoryLevel(32, 8, 1, 1)
        batch = torch.randn(4, 5, 8, 8, 10)
        forward, reverse = layer.recurrent(batch)
        for cell, seq, expected in [
            (layer.left, batch, forward),
            (layer.right, batch.flip(1), reverse[::-1]),
        ]:
            h = torch.zeros_like(seq[:, 0])
            for x, output in zip(seq.unbind(1), expected):
                r, z = cell.gates(torch.cat([x, h], 1)).sigmoid().chunk(2, 1)
                h = (1 - z) * h + z * cell.proposal(torch.cat([x, r * h], 1)).tanh()
                torch.testing.assert_close(h, output, rtol=1e-5, atol=1e-6)

    def test_ragged_time_and_batch(self):
        m = MyModel(steps=5).eval()
        b, k = 2, 5
        events = torch.randn(b, k, 8, 24, 32)
        frame = torch.rand(b, 3, 24, 32)
        captured = []
        handle = m.motion.encoder.register_forward_pre_hook(lambda mod, args: captured.append(args[0]))
        with torch.no_grad():
            states = m.estimate_trajectory(
                dict(image_input0=frame, image_input1=frame.flip(-1), event_motion=events)
            )
        handle.remove()
        self.assertEqual([t.size(0) for t in captured], [16, 4])
        recovered = torch.cat([x.unflatten(0, (2 * b, -1)) for x in captured], 1)
        torch.testing.assert_close(recovered[:b], events)
        torch.testing.assert_close(recovered[b:], -events.flip((1, 2)))
        for d in (0, 1):
            for level, (nodes, hints) in enumerate(states["tracks"][d]):
                self.assertEqual(hints.size(1), k)
                self.assertEqual(nodes.size(1), k + 1)
                u = states["endpoints"][d][level][0]
                torch.testing.assert_close(nodes[:, k if d == 0 else 0], u)
                torch.testing.assert_close(nodes[:, 0 if d == 0 else k], torch.zeros_like(u))

    def test_legacy_config(self):
        config = dict(steps=16, motion_bins=8, voxel_bins=16)
        self.assertEqual(
            architecture(
                dict(
                    config,
                    trajectory_mode="aligned",
                    propagate=True,
                    flow_aux=True,
                    occ_cues=True,
                    native_flows=True,
                    synth_head="blend",
                )
            ),
            config,
        )
        with self.assertRaises(ValueError):
            architecture(dict(config, trajectory_mode="fixed"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
