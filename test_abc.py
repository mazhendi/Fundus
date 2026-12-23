"""Offline checks for the single-split ABC model. No real test images."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch
from PIL import Image

from evaluate import predict
from fundus_abc import SGFM, SS2D, GlobalGatedSS2D, SpatialDWConv, affine_scan
from model import build_model, loss, training_loss
from plan_b import arguments, check_baseline
from plan_data import build_plan
from train import fit


class ABCModules(unittest.TestCase):
    def test_scan_and_gradients(self):
        for length in (1, 7, 64):
            a = torch.rand(2, 3, length, requires_grad=True, dtype=torch.float64)
            b = torch.randn_like(a, requires_grad=True)
            result = affine_scan(a, b)
            state = torch.zeros_like(a[..., 0])
            seq = []
            for i in range(length):
                state = a[..., i] * state + b[..., i]
                seq.append(state)
            ref = torch.stack(seq, -1)
            torch.testing.assert_close(result, ref)
            if length > 1:
                grad = torch.autograd.grad(result.square().mean(), (a, b))
                expected = torch.autograd.grad(ref.square().mean(), (a, b))
                torch.testing.assert_close(grad, expected)

    def test_direction_reassembly(self):
        scan = SS2D(8)
        x = torch.randn(2, 8, 3, 7)
        with torch.no_grad():
            scan.params.weight.zero_()
        torch.testing.assert_close(scan(x), x)

    def test_complementary_bands(self):
        for size in ((16, 16), (17, 19)):
            x = torch.randn(2, 8, *size)
            low, high = SGFM.split(x)
            torch.testing.assert_close(low + high, x)
            _, high = SGFM.split(torch.ones_like(x))
            torch.testing.assert_close(high, torch.zeros_like(high))

    def test_only_a_and_c_have_outer_residuals(self):
        x = torch.randn(2, 16, 5, 7)
        for module in (SpatialDWConv(16), SGFM(16), GlobalGatedSS2D(16, 16)):
            with torch.no_grad():
                module.out.weight.zero_()
                module.out.bias.zero_()
            expected = torch.zeros_like(x) if isinstance(module, SGFM) else x
            torch.testing.assert_close(module(x), expected)

    def test_masked_deep_supervision(self):
        heads = tuple(torch.randn(3, 2, 8, 8, requires_grad=True) for _ in range(4))
        valid = torch.tensor([[False, True], [True, False], [True, True]])
        y = torch.rand_like(heads[0]).round()
        weights = [8, 4, 2, 1]
        total = training_loss(heads, y, valid, weights)
        expected = (
            sum(w * loss(z[valid], y[valid]) for z, w in zip(heads, weights)) / 15
        )
        torch.testing.assert_close(total, expected)
        total.backward()
        for z in heads:
            self.assertEqual(z.grad[~valid].abs().sum(), 0)
            self.assertGreater(z.grad[valid].abs().sum(), 0)


@unittest.skipUnless(find_spec("segbone"), "run python setup_encoder.py first")
class ABCPipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        base = self.root / "origa" / "ROIs"
        for kind in ("image", "mask"):
            (base / kind).mkdir(parents=True)
        for i in range(8):
            image = Image.new("L", (64, 64), 255)
            image.paste(128, (8, 8, 56, 56))
            image.paste(0, (20, 20, 44, 44))
            for kind in ("image", "mask"):
                image.save(base / kind / f"{i}.png")
        self.args = [
            str(self.root),
            "--dataset",
            "origa",
            "--weights",
            "random",
            "--seed",
            "292",
            "--workers",
            "0",
            "--batch",
            "4",
            "--size",
            "64",
            "--epochs",
            "1",
            "--out",
            str(self.root / "runs"),
        ]

    def test_baseline_guard(self):
        baseline = arguments(self.args)
        p = build_plan(baseline)
        a = arguments(self.args + ["--model", "mit_b2_abc", "--check-baseline"])
        q = build_plan(a)
        self.assertNotEqual(p.directory, q.directory)
        self.assertEqual(p.manifest(a.root), q.manifest(a.root))
        config = {
            k: getattr(baseline, k)
            for k in ("size", "seed", "batch", "lr", "weights", "sampler", "eval_size")
        }
        config["plan"] = p.settings
        p.directory.mkdir(parents=True)
        (p.directory / "run.json").write_text(
            json.dumps({"manifest": p.manifest(a.root), "config": config})
        )
        check_baseline(a, q)
        q.train.reverse()
        with self.assertRaises(ValueError):
            check_baseline(a, q)

    def test_fit_resume_and_eval(self):
        a = arguments(self.args + ["--model", "mit_b2_abc"])
        p = build_plan(a)
        best = fit(a, "cpu", plan=p)
        self.assertTrue(best.exists())
        self.assertFalse((p.directory / "best-test").exists())
        a.resume = True
        self.assertEqual(fit(a, "cpu", plan=p), best)
        ck = torch.load(best, map_location="cpu", weights_only=True)
        net = build_model(ck["plan"]["model"])
        net.load_state_dict(ck["model"])
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            heads = net(x)
            self.assertEqual(len(heads), 4)
            self.assertTrue(all(z.shape == (2, 2, 64, 64) for z in heads))
            pred = predict(net.eval(), x, 64, p)
            self.assertEqual(pred.shape, (2, 2, 64, 64))
            self.assertFalse((pred[:, 0] & ~pred[:, 1]).any())
