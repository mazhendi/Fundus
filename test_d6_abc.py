"""Offline D6 ABC checks, including native guidance and partial-label gradients."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from anatodino import VARIANTS
from d6_abc import MDC, RCA, NestedScan
from model import build_model, checkpoint_weights, restore_weights, training_loss
from run_d6 import job_for
from run_d6_abc import comparison, variant_job
from test_d6 import TinySpatial


def make(variant):
    torch.manual_seed(292)
    with patch("spatial_backbones.MiTSpatial", TinySpatial):
        return build_model("anatodino_b", backbone="d6", modules=variant)


class Blocks(unittest.TestCase):
    def test_moments(self):
        block = MDC(64)
        with torch.no_grad():
            block.logits.normal_()
            block.out.weight.normal_()
        k = block.kernels()
        self.assertLess(k.sum((-1, -2)).abs().max(), 2e-6)
        torch.testing.assert_close(k[:, :2], -k[:, :2].flip((-1, -2)))
        torch.testing.assert_close(k[:, 2], k[:, 2].flip((-1, -2)))
        x = torch.ones(1, 64, 8, 12)
        torch.testing.assert_close(block(x), x, rtol=0, atol=1e-5)

    def test_rca_masks_and_borders(self):
        block = RCA()
        nn.init.normal_(block.out.weight)
        s = torch.randn(1, 2, 4, 5, requires_grad=True)
        mask = block.masks(s, (8, 10))
        self.assertFalse(mask.requires_grad)
        torch.testing.assert_close(mask.sum(1), torch.ones(1, 8, 10))
        high, low = torch.ones(1, 64, 8, 10), torch.randn(1, 64, 4, 5)
        # Constant V cannot create a contrast even for windows crossing padding.
        self.assertLess(block(high, low, s).abs().max(), 1e-5)
        y = block(torch.randn_like(high), low, s)
        self.assertGreater(y.abs().max(), 1e-4)
        y.sum().backward()
        self.assertIsNone(s.grad)
        empty = torch.full_like(s, -1000)
        self.assertEqual(block(torch.randn_like(high), low, empty).abs().max(), 0)

    def test_nested_gates_and_no_line_wrap(self):
        cup, disc = NestedScan(True), NestedScan(False)
        prob = torch.tensor([[[[0.0, 1.0, 1.0], [1.0, 1.0, 0.0]]]])
        torch.testing.assert_close(
            cup.log_gate(prob).exp().flatten(), torch.tensor([1.0, 0.5, 0.5])
        )
        torch.testing.assert_close(
            disc.log_gate(prob).exp().flatten(), torch.tensor([1.0, 1.0, 0.5])
        )
        x = torch.zeros(1, 32, 4, 7)
        x[:, :, 1, 6] = torch.randn(32)
        y = cup(x, torch.zeros(1, 2, 4, 7))
        self.assertGreater(y[:, :, 1, 6].abs().max(), 0)
        # One nonzero input can propagate only on its own row and column.
        self.assertEqual(y[:, :, [0, 2, 3], :6].abs().max(), 0)


class Integration(unittest.TestCase):
    def test_all_switches_equivalent_at_init(self):
        x = torch.randn(2, 3, 64, 64)
        full = make("abc").state_dict()
        with torch.no_grad():
            expected = make("none").eval()(x)
            for v in VARIANTS:
                with self.subTest(variant=v):
                    net = make(v)
                    for name, letter in zip(("mdc", "rca", "nssm"), "abc"):
                        self.assertEqual(getattr(net, name) is not None, letter in v)
                    for name, weight in net.state_dict().items():
                        self.assertTrue(torch.equal(weight, full[name]), name)
                    z = net.train()(x)
                    self.assertEqual(len(z), 4)
                    self.assertTrue(all(s.shape == (2, 2, 64, 64) for s in z))
                    torch.testing.assert_close(net.eval()(x), expected, atol=0, rtol=0)

    def test_parallel_paths_restore_and_supervision(self):
        net = make("abc")
        seen = {}

        def save(name):
            def hook(module, args, out):
                seen[name] = (args, out)

            return hook

        for key, mod in (
            ("f1", net.fuse[0]),
            ("s2", net.heads[1]),
            ("b", net.rca),
            ("c", net.nssm),
        ):
            mod.register_forward_hook(save(key))
        x = torch.randn(2, 3, 64, 64)
        y = torch.rand(2, 2, 64, 64)
        valid = torch.tensor([[False, True], [True, False]])
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        for _ in range(2):
            opt.zero_grad()
            z = net(x)
            training_loss(z, y, valid, [8, 4, 2, 1]).backward()
            for name, p in net.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(p.grad.isfinite().all(), name)
            opt.step()
        for p in [
            net.mdc[0].logits,
            net.rca.query.weight,
            net.nssm.cup.strength,
            net.nssm.disc.strength,
        ]:
            self.assertGreater(p.grad.abs().max(), 0)
        seen.clear()
        with torch.no_grad():
            expected = net.eval()(x)
        self.assertIs(seen["b"][0][0], seen["f1"][1])
        self.assertIs(seen["b"][0][1], seen["c"][0][0])
        for key in ("b", "c"):
            self.assertIs(seen[key][0][-1], seen["s2"][1])
        plan = {"model": "anatodino_b", "backbone": "d6", "modules": "abc"}
        ck = {"model": checkpoint_weights(net, plan), "plan": plan}
        copy = make("abc")
        restore_weights(copy, ck, "imagenet")
        torch.testing.assert_close(copy.eval()(x), expected)
        with self.assertRaises(RuntimeError):
            restore_weights(make("b"), ck, "imagenet")

    def test_plan_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "six.json").write_text(
                json.dumps({"crop": "test", "usable": {"origa": 12}})
            )
            for name in ("image", "mask"):
                d = root / "origa" / "ROIs" / name
                d.mkdir(parents=True)
                for i in range(12):
                    Image.new("L", (32, 32)).save(d / f"{i}.png")
            ref = job_for(root, root / "out", "origa", 292, "d6")
            jobs = [ref] + [variant_job(ref, v) for v in VARIANTS[1:]]
            self.assertEqual(len({j.plan.directory for j in jobs}), 8)
            for job in jobs:
                self.assertEqual(job.plan.settings["head_weights"], [8, 4, 2, 1])
                self.assertEqual(job.plan.manifest(root), ref.plan.manifest(root))
                self.assertFalse(job.args.test)

    def test_delta_units(self):
        rows = [
            {
                "dataset": "g1020",
                "model": m,
                "oc_dice": x,
                "od_dice": 0.97,
                "mean_dice": (x + 0.97) / 2,
            }
            for m, x in [("d6", 0.86), ("b", 0.87)]
        ]
        self.assertAlmostEqual(comparison(rows)[1]["delta_mean_dice_pp"], 0.5)
