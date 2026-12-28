"""Offline D7 ablation tests. No downloads or real checkpoints required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from anatodino import VARIANTS
from d7_abc import ASSSM, CSDA, BODConv, auxiliary_losses, extents, normal_target
from model import build_model, training_loss
from plan_b import arguments
from run_d6 import job_for
from run_d7 import EXTRA
from run_d7_abc import DEFAULT, comparison, variant_job
from test_d6 import TinySpatial


class Modules(unittest.TestCase):
    def test_normal_and_tangent_samples(self):
        x = torch.arange(49).reshape(1, 1, 7, 7).float()
        n = torch.zeros(1, 2, 7, 7)
        n[:, 0] = 1
        taps = BODConv.sample(x, n).reshape(1, 2, 7, 7, 5)[0, :, 3, 3]
        torch.testing.assert_close(taps[0], x[0, 0, 3, 1:6])
        torch.testing.assert_close(taps[1], x[0, 0, 1:6, 3].flip(0))

    def test_closest_valid_outward_normal_and_ties(self):
        y = torch.zeros(1, 2, 32, 32, dtype=torch.bool)
        y[:, :, 8:24, 10:22] = True
        n, keep = normal_target(y, torch.tensor([[False, True]]))
        self.assertTrue(keep[0, 0, 15, 10])
        self.assertFalse(keep[0, 0, 15, 0])
        self.assertLess(n[0, 0, 15, 10], -0.99)
        self.assertGreater(n[0, 1, 23, 15], 0.99)
        self.assertFalse(normal_target(y, torch.ones(1, 2, dtype=torch.bool))[1].any())
        torch.testing.assert_close(extents(y)[0, 0], torch.tensor([12 / 32, 16 / 32]))

    def test_partial_and_empty_masks(self):
        y = torch.zeros(1, 2, 32, 32)
        y[:, :, 5:22, 4:24] = 1
        s = torch.full((1, 2, 2), 0.3, requires_grad=True)
        aux = {"normals": [torch.randn(1, 2, 8, 8)], "scale": s}
        valid = torch.tensor([[False, True]])
        before = auxiliary_losses(aux, y, valid)
        y[:, 0] = 0
        after = auxiliary_losses(aux, y, valid)
        torch.testing.assert_close(before, after)
        after["scale"].backward()
        self.assertEqual(s.grad[0, 0].abs().sum(), 0)
        self.assertGreater(s.grad[0, 1].abs().sum(), 0)
        self.assertEqual(sum(auxiliary_losses(aux, y * 0, valid).values()), 0)

    def test_center_ring_and_border(self):
        m = torch.zeros(1, 1, 7, 7)
        m[:, :, 2:5, 2:5] = 1
        center, ring = CSDA.neighborhoods(m)
        self.assertEqual(center[0, 0, 3, 3], 1)
        self.assertEqual(ring[0, 0, 3, 3], 0)
        for out in CSDA.neighborhoods(torch.ones_like(m)):
            torch.testing.assert_close(out, torch.ones_like(m))

    def test_scale_controls_memory_without_row_leakage(self):
        net = ASSSM()
        x = torch.zeros(1, 2, 64, 3, 8)
        x[:, :, :, 0, 0] = 1
        scale = torch.tensor([[0.25, 0.75]])
        y = net.axial(x, scale)
        self.assertGreater(y[0, 1, 0, 0, 3], y[0, 0, 0, 0, 3])
        self.assertEqual(y[:, :, :, 1:].abs().max(), 0)
        torch.testing.assert_close(y.flip(-1), net.axial(x.flip(-1), scale))
        torch.testing.assert_close(net.axial(x + 1, scale), y + 1)

    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_all_subsets_and_equal_initialization(self):
        def make(variant, backbone="d7_abc"):
            torch.manual_seed(292)
            return build_model("anatodino_b", backbone=backbone, modules=variant)

        base = make("none", "d7")
        full = make("abc")
        x = torch.randn(1, 3, 64, 96)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                net = make(variant)
                for cls, letter, n in (
                    (BODConv, "a", 3),
                    (CSDA, "b", 3),
                    (ASSSM, "c", 1),
                ):
                    self.assertEqual(
                        sum(isinstance(m, cls) for m in net.modules()),
                        n if letter in variant else 0,
                    )
                expected = full.state_dict()
                original = base.state_dict()
                for k, v in net.state_dict().items():
                    self.assertTrue(
                        torch.equal(v, expected[k] if k in expected else original[k]), k
                    )
                if variant == "none":
                    net.load_state_dict(original, strict=True)
                z, aux = net(x, return_aux=True)
                self.assertEqual(len(z), 4)
                self.assertEqual(len(aux["normals"]), 3 if "a" in variant else 0)
                self.assertEqual(aux["scale"] is not None, "c" in variant)
                with torch.no_grad():
                    torch.testing.assert_close(net.eval()(x), z[0])

    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_abc_gradients_and_eval_heads(self):
        net = build_model("anatodino_b", backbone="d7_abc")
        x = torch.randn(2, 3, 64, 96)
        y = torch.zeros(2, 2, 64, 96)
        y[0, 0, 20:38, 30:53] = 1
        y[:, 1, 12:50, 15:73] = 1
        valid = torch.tensor([[True, True], [False, True]])
        seen = []
        for head in net.heads:
            head.register_forward_hook(lambda m, x, o: seen.append(o.shape[-2:]))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z, aux = net(x, return_aux=True)
        self.assertEqual(seen, [(16, 24), (8, 12), (4, 6), (2, 3)])
        terms = auxiliary_losses(aux, y, valid)
        self.assertEqual(set(terms), {"direction", "scale"})
        (training_loss(z, y, valid, [8, 4, 2, 1]) + sum(terms.values())).backward()
        for k, p in net.named_parameters():
            self.assertIsNotNone(p.grad, k)
            self.assertTrue(p.grad.isfinite().all(), k)
        seen.clear()
        with torch.no_grad():
            self.assertEqual(net.eval()(x).shape, y.shape)
        self.assertEqual(seen, [(16, 24)])


class Queue(unittest.TestCase):
    def test_separate_directories_and_matching_splits(self):
        self.assertEqual(DEFAULT, ("a", "b", "c", "abc"))
        opts = ["root", "--model", "anatodino_b", "--backbone", "d7_abc"]
        self.assertEqual(arguments(opts).modules, "abc")
        self.assertEqual(arguments(opts + ["--modules", "none"]).backbone, "d7")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "six.json").write_text(
                json.dumps({"crop": "test", "usable": {"origa": 12}})
            )
            for part in ("image", "mask"):
                folder = root / "origa" / "ROIs" / part
                folder.mkdir(parents=True)
                for i in range(12):
                    Image.new("L", (32, 32)).save(folder / f"{i}.png")
            ref = job_for(root, root / "out", "origa", 292, "d7")
            paths = {ref.plan.directory}
            for v in VARIANTS[1:]:
                job = variant_job(ref, v)
                self.assertFalse(job.args.test)
                self.assertEqual(job.plan.settings["head_weights"], [8, 4, 2, 1])
                self.assertEqual(job.plan.manifest(root), ref.plan.manifest(root))
                paths.add(job.plan.directory)
            self.assertEqual(len(paths), 8)
            ref.plan.train.reverse()
            with self.assertRaises(ValueError):
                variant_job(ref, "abc")

    def test_macro_units(self):
        rows = []
        ds = ("g1020", "origa")
        for d, gain in zip(ds, (0.01, -0.002)):
            for model, g in (("d7", 0), ("d7_a", gain)):
                rows.append(
                    dict(
                        dataset=d,
                        model=model,
                        oc_dice=0.8 + g,
                        od_dice=0.96,
                        mean_dice=0.88 + g / 2,
                        **dict.fromkeys(EXTRA, 1 - g),
                    )
                )
        with self.assertRaises(ValueError):
            comparison(rows[:-1], ds, ["a"])
        row = comparison(rows, ds, ["a"])[-1]
        self.assertEqual(row["dataset"], "macro")
        self.assertAlmostEqual(row["delta_mean_dice_pp"], 0.2)
        self.assertAlmostEqual(row["delta_oc_assd"], -0.004)
