"""Numerical checks for appearance enhancement and confidence-aware propagation."""

import unittest
import torch
from models.propagation import FlowPropagation, TrajectoryPropagation, _weighted, _pool_sources
from models.enhancement import PairEnhancer
from models.model import MyModel
from models.losses import objective


class PropagationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)
        torch.set_num_threads(2)

    def test_packed_matches_independent_softmax(self):
        scores = torch.randn(2, 7, 11, requires_grad=True)
        delta = torch.randn(2, 11, 5, 2, requires_grad=True)
        g = torch.rand(2, 11, 5, 1, requires_grad=True)
        got, ok = _weighted(scores, torch.cat((delta * g, g), -1).flatten(2))
        self.assertTrue(ok.all())
        ref = torch.stack(
            [(scores + g[:, :, i, 0].log()[:, None]).softmax(-1) @ delta[:, :, i] for i in range(5)], 2
        )
        torch.testing.assert_close(got, ref)
        for a, b in zip(
            *(torch.autograd.grad(x.square().mean(), (scores, delta, g)) for x in (got, ref))
        ):
            torch.testing.assert_close(a, b)

    def test_node_specific_donors_and_motion_boundary(self):
        feat = torch.ones(1, 4, 1, 3)
        flow = torch.zeros(1, 2, 1, 3)
        conf = torch.ones(1, 1, 1, 3)
        valid = conf.bool()
        delta = torch.zeros(1, 3, 2, 1, 3)
        g = torch.zeros_like(delta[:, :, :1])
        g[:, 0, :, :, [0, 2]] = 1
        g[:, 1, :, :, 2] = 1
        delta[:, 0, 0, 0, 0] = 4
        delta[:, 0, 0, 0, 2] = -4
        delta[:, 1, 0, 0, 2] = 6
        for radius in (0, 1):
            prop = TrajectoryPropagation(4, radius, 1.0)
            x = prop(feat, flow, conf, delta, g, valid)
            self.assertAlmostEqual(x[0, 0, 0, 0, 1].item(), 0.0, places=5)
            self.assertAlmostEqual(x[0, 1, 0, 0, 1].item(), 6.0, places=5)
            self.assertEqual(x[0, 0, 0, 0, 0].item(), 4.0)
            self.assertTrue((x[:, 2] == 0).all())
            other = flow.clone()
            other[:, 0, 0, 2] = 50
            x = prop(feat, other, conf, delta, g, valid)
            self.assertGreater(x[0, 0, 0, 0, 1].item(), 3.99)
            self.assertEqual(x[0, 1, 0, 0, 1].item(), 0.0)
            # An unreliable endpoint cannot veto the only good event observation.
            x = prop(feat, other, conf * 0, delta, g, valid)
            self.assertAlmostEqual(x[0, 1, 0, 0, 1].item(), 6.0, places=5)

    def test_appearance_and_no_wrap(self):
        prop = TrajectoryPropagation(2, 1, 1.0)
        with torch.no_grad():
            prop.embed.weight.zero_()
            prop.embed.weight[:2, :, 0, 0].copy_(torch.eye(2))
        f = torch.tensor([[[[1.0, 1.0, -1.0], [1.0, 1.0, -1.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]])
        flow = torch.zeros_like(f)
        c = torch.ones_like(f[:, :1])
        val = f[:, None] * 5
        g = torch.zeros_like(c[:, None])
        g[..., 0, 0] = g[..., 0, 2] = 1
        x = prop(f, flow, c, val, g, c.bool())
        self.assertGreater(x[0, 0, 0, 0, 1].item(), 4.99)
        g[..., 0, 0] = 0
        x = prop(f, flow, c, val, g, c.bool())
        self.assertEqual(x[0, 0, 0, 1, 0].item(), 0.0)

    def test_masked_and_no_donor_fallback(self):
        for radius in (0, 2):
            f = torch.randn(2, 8, 4, 5)
            flow = torch.randn(2, 2, 4, 5)
            c = torch.zeros(2, 1, 4, 5)
            valid = torch.ones_like(c, dtype=torch.bool)
            valid[0] = False
            valid[1, :, :, 4] = False
            c[..., 4] = 1
            torch.testing.assert_close(FlowPropagation(8, radius)(f, flow, c, valid), flow)
            prop = TrajectoryPropagation(8, radius, 2.0)
            gate = c[:, None] + 0.01
            delta = flow[:, None]
            torch.testing.assert_close(
                prop(f, flow, c, delta, gate, valid), 0.01 * delta * valid[:, None]
            )

    def test_pooled_source_mask(self):
        valid = torch.ones(2, 1, 65, 79)
        valid[0] = 0
        data = torch.ones(2, 7, 65, 79)
        pooled = _pool_sources(data, valid)
        self.assertLessEqual(pooled.size(2) * pooled.size(3), 4096)
        self.assertTrue((pooled[0] == 0).all())
        self.assertTrue((pooled[1] == 1).all())

    def test_pair_swap_and_vacant_windows(self):
        layer = PairEnhancer(16, 2, 4)
        x = torch.randn(4, 16, 7, 13, requires_grad=True)
        valid = torch.zeros(4, 1, 7, 13, dtype=torch.bool)
        valid[:, :, :6, :5] = True
        y = layer(x, valid)
        torch.testing.assert_close(y.roll(2, 0), layer(x.roll(2, 0), valid))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(((~valid) * y == 0).all())
        y[0, 2].sum().backward()
        self.assertGreater(x.grad[2].abs().sum().item(), 0)
        self.assertEqual(x.grad[1].abs().sum().item(), 0)

    def test_new_parameters_receive_gradients(self):
        m = MyModel(steps=4)
        batch = {key: torch.rand(1, 3, 24, 32) for key in ("image_input0", "image_input1", "target")}
        batch.update(
            event_motion=torch.randn(1, 4, 8, 24, 32),
            time=torch.tensor([0.39]),
            event_input_0t=torch.randn(1, 16, 24, 32),
            event_input_t1=torch.randn(1, 16, 24, 32),
        )
        for stage in ("endpoint", "trajectory"):
            m.zero_grad(set_to_none=True)
            m.set_stage(stage)
            out = m(batch)
            loss, _ = objective(stage, out, batch)
            loss.backward()
            if stage == "endpoint":
                self.assertEqual(len(out["before_propagation"][0]), 2)
                modules = [*m.endpoint.enhance, *m.endpoint.propagate]
            else:
                modules = [level.propagate for level in m.motion.levels]
            for mod in modules:
                for name, p in mod.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    self.assertGreater(p.grad.abs().sum().item(), 0, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
