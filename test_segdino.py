import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image, ImageDraw

from evaluate import evaluate
from model import build_model, initialize, loss
from plan_b import arguments
from plan_data import build_plan
from run_segdino import check_reference
from setup_segdino import VENDOR, WEIGHTS
from train import fit, save


class SegDinoTests(unittest.TestCase):
    def test_options(self):
        old = arguments(["data"])
        self.assertEqual((old.model, old.lr, old.weights), ("mit_b2", 2e-4, "imagenet"))
        new = arguments(["data", "--model", "segdino_s"])
        self.assertEqual((new.lr, new.weights), (1e-4, WEIGHTS))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments(["data", "--model", "segdino_s", "--size", "255"])

    def test_reference_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ("train", "test"):
                for kind in ("image", "mask"):
                    directory = root / "Domain2" / split / "ROIs" / kind
                    directory.mkdir(parents=True)
                    for i in range(5):
                        (directory / f"{i}.png").touch()
            old = arguments([temp])
            ref = build_plan(old)
            a = arguments([temp, "--model", "segdino_s"])
            plan = build_plan(a)
            keys = (
                "seed",
                "size",
                "eval_size",
                "sampler",
                "batch",
                "lr",
                "amp",
                "weights",
            )
            config = {k: getattr(old, k) for k in keys}
            config["plan"] = ref.settings
            (root / "run.json").write_text(
                json.dumps({"config": config, "manifest": ref.manifest(root)})
            )
            check_reference(a, plan, root)
            plan.settings["audit_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "audit"):
                check_reference(a, plan, root)
            plan.train.reverse()
            with self.assertRaisesRegex(ValueError, "Split"):
                check_reference(a, plan, root)

    @unittest.skipUnless(VENDOR.exists(), "run python setup_segdino.py first")
    def test_forward_partial_labels_and_initialization(self):
        torch.manual_seed(292)
        m = build_model("segdino_s")
        self.assertEqual(
            sum(p.numel() for p in m.parameters() if p.requires_grad), 24901002
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encoder.pth"
            with self.assertRaises(FileNotFoundError):
                initialize(m, str(path))
            path.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                initialize(m, str(path))
            # Exercise strict state loading without distributing Meta weights.
            torch.save(m.net.backbone.state_dict(), path)
            with patch("segdino.hashlib.sha256") as h:
                h.return_value.hexdigest.return_value = "08c60483" + "0" * 56
                initialize(m, str(path))
                torch.save({}, path)
                with self.assertRaises(RuntimeError):
                    initialize(m, str(path))

        x = torch.rand(2, 3, 256, 256) * 2 - 1
        m.eval()  # training uses random RoPE coordinate rescaling
        z = m(x)
        self.assertEqual(z.shape, (2, 2, 256, 256))
        with torch.no_grad():
            ref = m.net(((x + 1) / 2 - m.mean) / m.std)
            torch.testing.assert_close(z, ref)
        z.retain_grad()
        valid = torch.tensor([[True, True], [False, True]])
        y = torch.zeros_like(z)
        y[:, 1, 40:210, 40:210] = 1
        y[0, 0, 90:160, 90:160] = 1
        loss(z, y, valid).backward()
        self.assertTrue(torch.equal(z.grad.abs().sum((-2, -1)) > 0, valid))
        self.assertTrue(m.net.backbone.patch_embed.proj.weight.grad.abs().sum() > 0)
        self.assertTrue(
            all(
                torch.isfinite(p.grad).all()
                for p in m.parameters()
                if p.grad is not None
            )
        )

    @unittest.skipUnless(VENDOR.exists(), "run python setup_segdino.py first")
    def test_synthetic_resume_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "test"):
                base = root / "Domain2" / split / "ROIs"
                for d in ("image", "mask"):
                    (base / d).mkdir(parents=True)
                for j in range(5):
                    mask = Image.new("L", (64, 64), 255)
                    draw = ImageDraw.Draw(mask)
                    draw.ellipse((6, 6, 58, 58), fill=128)
                    draw.ellipse((20, 20, 44, 44), fill=0)
                    mask.save(base / "mask" / f"{j}.png")
                    mask.convert("RGB").save(base / "image" / f"{j}.png")
            opts = [
                tmp,
                "--out",
                str(root / "runs"),
                "--size",
                "64",
                "--epochs",
                "2",
                "--workers",
                "0",
                "--batch",
                "4",
                "--visuals",
                "0",
            ]
            old = build_plan(arguments(opts))
            a = arguments(opts + ["--model", "segdino_s", "--weights", "random"])
            plan = build_plan(a)
            self.assertNotIn("model", old.settings)
            self.assertEqual(old.manifest(root), plan.manifest(root))
            self.assertNotEqual(plan.directory, old.directory)
            self.assertIn("random", plan.directory.parts)

            def interrupt(state, path):
                save(state, path)
                if path.name == "last.pt":
                    raise InterruptedError

            with patch("train.save", interrupt), self.assertRaises(InterruptedError):
                fit(a, "cpu", plan=plan)
            a.resume = True
            best = fit(a, "cpu", plan=plan)
            rows = json.loads((plan.directory / "history.json").read_text())
            self.assertEqual([r["epoch"] for r in rows], [1, 2])
            self.assertFalse((plan.directory / "best-test").exists())
            evaluate(a, best, "cpu", plan=plan)
            self.assertTrue((plan.directory / "best-test" / "summary.json").is_file())
