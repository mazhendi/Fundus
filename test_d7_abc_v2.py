"""Offline checks for D7 v2 without patient data or network access."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from anatodino import VARIANTS
from d7_abc_v2 import AMSP, ASIM, KEY_DIM, VERSION, AdaptiveUpsample
from model import build_model, model_from_plan, training_loss
from plan_b import arguments
from run_d6 import job_for
from run_d7_abc import variant_job as old_job
from run_d7_abc_v2 import BACKBONE, DEFAULT, main, variant_job
from test_d6 import TinySpatial


class Operators(unittest.TestCase):
    def test_spectral_gain_preserves_phase_and_handles_zero_and_odd_width(self):
        block = ASIM(8)
        for width in (12, 13):
            x = torch.randn(2, 8, 7, width)
            x[0].zero_()
            x.requires_grad_()
            z = torch.fft.rfft2(block.reduce(x), norm="ortho")
            gain = block.spectral_gain(z.abs(), width)
            self.assertTrue(((gain >= 0) & (gain <= 2)).all())
            ref = torch.polar(z.abs() * gain, z.angle())
            y = block(x)
            expected = torch.fft.irfft2(ref, s=(7, width), norm="ortho")
            torch.testing.assert_close(y, x + block.expand(expected))
            self.assertEqual(y[0].abs().max(), 0)
            y.square().mean().backward()
            self.assertTrue(x.grad.isfinite().all())

    def test_reassembly_matches_explicit_reference(self):
        m = AdaptiveUpsample(4, 7)
        skip = torch.randn(1, 4, 5, 8)
        coarse = torch.randn(1, 7, 3, 4)
        v = torch.randn(1, 3, 3, 4)
        with torch.no_grad():
            got = m(skip, coarse, v)
            q, k = m.query(skip), m.key(coarse)
            for y in range(5):
                for x in range(8):
                    cells = [
                        (min(2, max(0, y // 2 + i)), min(3, max(0, x // 2 + j)))
                        for i in (-1, 0, 1)
                        for j in (-1, 0, 1)
                    ]
                    keys, values = [
                        torch.stack([t[0, :, i, j] for i, j in cells]) for t in (k, v)
                    ]
                    score = keys @ q[0, :, y, x] / KEY_DIM**0.5
                    torch.testing.assert_close(
                        got[0, :, y, x], score.softmax(0) @ values
                    )
            with self.assertRaises(ValueError):
                m(skip[:, :, :3], coarse, v)

    def test_bridge_grids_and_pixelwise_weights(self):
        m = AMSP(16, 8)
        sizes, weights = [], []
        for proj in m.context:
            proj.register_forward_hook(lambda _, x, o: sizes.append(o.shape[-2:]))
        m.mix.register_forward_hook(lambda _, x, o: weights.append(o))
        x = torch.randn(2, 16, 8, 8)
        self.assertEqual(m(x).shape, x.shape)
        self.assertEqual(sizes, [(4, 4), (2, 2), (1, 1)])
        torch.testing.assert_close(weights[0].sum(1), torch.ones(2, 8, 8))


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class Network(unittest.TestCase):
    def test_eight_variants_keep_shared_initialization_and_ds4(self):
        def make(variant, backbone=BACKBONE):
            torch.manual_seed(292)
            return build_model("anatodino_b", backbone=backbone, modules=variant)

        base = make("none", "d7")
        rng = torch.get_rng_state()
        full = make("abc").state_dict()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        x = torch.randn(1, 3, 64, 96)
        with torch.no_grad():
            for v in VARIANTS:
                with self.subTest(variant=v):
                    net = make(v)
                    for cls, letter, n in (
                        (ASIM, "a", 3),
                        (AdaptiveUpsample, "b", 3),
                        (AMSP, "c", 1),
                    ):
                        count = sum(isinstance(m, cls) for m in net.modules())
                        self.assertEqual(count, n if letter in v else 0)
                    original = base.state_dict()
                    for k, value in net.state_dict().items():
                        self.assertTrue(
                            torch.equal(value, full[k] if k in full else original[k]), k
                        )
                    outputs = net(x)
                    self.assertEqual([t.shape for t in outputs], [(1, 2, 64, 96)] * 4)
                    if v == "none":
                        net.load_state_dict(original, strict=True)
                        torch.testing.assert_close(outputs, base(x), rtol=0, atol=0)
                    torch.testing.assert_close(net.eval()(x), outputs[0])

    def test_amp_masked_gradients_and_reload(self):
        config = {
            "model": "anatodino_b",
            "backbone": BACKBONE,
            "modules": "abc",
            "head_weights": [8, 4, 2, 1],
        }
        net = model_from_plan(config)
        x = torch.randn(2, 3, 64, 96)
        y = torch.rand(2, 2, 64, 96).round()
        valid = torch.tensor([[False, True], [True, True]])
        seen = []
        for head in net.heads:
            head.register_forward_hook(lambda _, x, o: seen.append(o.shape[-2:]))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z = net(x)
        self.assertEqual(seen, [(16, 24), (8, 12), (4, 6), (2, 3)])
        loss = training_loss(z, y, valid, config["head_weights"])
        changed = y.clone()
        changed[0, 0] = 1 - changed[0, 0]
        torch.testing.assert_close(loss, training_loss(z, changed, valid, [8, 4, 2, 1]))
        loss.backward()
        for k, p in net.named_parameters():
            self.assertIsNotNone(p.grad, k)
            self.assertTrue(p.grad.isfinite().all(), k)
        copy = model_from_plan(config)
        copy.load_state_dict(net.state_dict(), strict=True)
        seen.clear()
        with torch.no_grad():
            torch.testing.assert_close(net.eval()(x), copy.eval()(x))
        self.assertEqual(seen, [(16, 24)])


class Queue(unittest.TestCase):
    def test_control_and_variant_paths(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", BACKBONE]
        self.assertEqual(arguments(opts).modules, "abc")
        self.assertEqual(arguments(opts + ["--modules", "none"]).backbone, "d7")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "six.json").write_text(
                json.dumps({"crop": "test", "usable": {"origa": 12}})
            )
            for name in ("image", "mask"):
                folder = root / "origa" / "ROIs" / name
                folder.mkdir(parents=True)
                for i in range(12):
                    Image.new("L", (32, 32)).save(folder / f"{i}.png")
            ref = job_for(root, root / "out", "origa", 292, "d7")
            paths = {ref.plan.directory, old_job(ref, "abc").plan.directory}
            for v in VARIANTS[1:]:
                job = variant_job(ref, v)
                self.assertFalse(job.args.test)
                self.assertEqual(job.code, "d7_v2_" + v)
                self.assertEqual(job.plan.settings["head_weights"], [8, 4, 2, 1])
                self.assertIn(VERSION, job.plan.directory.parts)
                self.assertEqual(job.plan.manifest(root), ref.plan.manifest(root))
                paths.add(job.plan.directory)
            self.assertEqual(len(paths), 9)
            ref.plan.train.reverse()
            with self.assertRaises(ValueError):
                variant_job(ref, "abc")

    def test_default_queue_labels_match_report(self):
        with (
            patch("sys.argv", ["run_d7_abc_v2.py", "--dry-run"]),
            patch("run_d7_abc_v2.prepare") as prepare,
            patch("run_d7_abc.run_matched") as run,
        ):
            main()
        self.assertEqual(DEFAULT, ("a", "b", "c", "abc"))
        self.assertEqual(tuple(prepare.call_args.args[2]), ("g1020", "origa"))
        self.assertEqual(prepare.call_args.args[3], DEFAULT)
        args, _, folder = run.call_args.args
        self.assertEqual(folder, BACKBONE)
        self.assertEqual(args.variants, ["v2_" + v for v in DEFAULT])


if __name__ == "__main__":
    unittest.main()
