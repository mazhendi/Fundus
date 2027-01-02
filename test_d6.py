"""Offline D6 equivalence, protocol, restart and paired statistics tests."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from model import build_model, checkpoint_weights, restore_weights, training_loss
from plan_b import arguments
from run_d6 import DATASETS, MODELS, SEEDS, aggregate, inspect_run, job_for
from test_anatodino import SmallEncoder


class TinySpatial(nn.Module):
    channels = (64, 128, 320, 512)

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv2d(3, c, 1, stride=4 << i) for i, c in enumerate(self.channels)
        )

    def forward(self, x):
        return [layer(x) for layer in self.layers]


class D6Tests(unittest.TestCase):
    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_same_as_d5_without_semantics(self):
        with patch("anatodino.DinoB14", SmallEncoder):
            d5 = build_model("anatodino_b", backbone="d5")
        with patch(
            "anatodino.DinoB14",
            side_effect=AssertionError("D6 must not instantiate DINO"),
        ):
            d6 = build_model("anatodino_b", backbone="d6")
            copy = build_model("anatodino_b", backbone="d6")
        self.assertIsNone(d6.encoder)
        self.assertIsNone(d6.c)
        self.assertIsInstance(d6.b, nn.Identity)
        self.assertTrue(all(f.value is None and f.adapter is None for f in d6.fuse))
        self.assertTrue(all(p.requires_grad for p in d6.parameters()))
        x = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            for fusion in d5.fuse:
                fusion.value.weight.zero_()
                fusion.value.bias.zero_()
            shared = d6.state_dict()
            d6.load_state_dict(
                {k: v for k, v in d5.state_dict().items() if k in shared}, strict=True
            )
            torch.testing.assert_close(d5.train()(x), d6.train()(x), atol=0, rtol=0)
            torch.testing.assert_close(d5.eval()(x), d6.eval()(x), atol=0, rtol=0)
        z = d6.train()(x)
        self.assertEqual(len(z), 4)
        valid = torch.tensor([[False, True], [True, False]])
        training_loss(z, torch.rand_like(z[0]), valid, [8, 4, 2, 1]).backward()
        for name, p in d6.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
        torch.optim.SGD(d6.parameters(), lr=0.01).step()
        plan = {"model": "anatodino_b", "backbone": "d6", "modules": "none"}
        ck = {"model": checkpoint_weights(d6, plan), "plan": plan}
        with patch("dino_b14.verified_path", side_effect=AssertionError()):
            restore_weights(copy, ck, "imagenet")
        torch.testing.assert_close(copy.eval()(x), d6.eval()(x), atol=0, rtol=0)

    def test_d6_modules_and_reject_other_weights(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", "d6"]
        self.assertEqual(arguments(opts).modules, "none")
        self.assertEqual(arguments(opts + ["--modules", "abc"]).modules, "abc")
        for bad in (
            ["--modules", "invalid"],
            ["--weights", "random"],
            ["--weights", "dinov2"],
        ):
            with (
                self.assertRaises(SystemExit),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                arguments(opts + bad)

    def test_split_and_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "six.json").write_text(
                json.dumps({"crop": "test", "usable": {"rim": 12}})
            )
            for name in ("image", "mask"):
                path = root / "rim" / "ROIs" / name
                path.mkdir(parents=True)
                for i in range(12):
                    Image.new("L", (32, 32)).save(path / f"{i}.png")
            jobs = [
                job_for(root, root / "out", "rim", s, c) for s in SEEDS for c in MODELS
            ]
            self.assertEqual(len({j.plan.directory for j in jobs}), 9)
            j = jobs[-1]
            p, a = j.plan, j.args
            self.assertTrue(
                all(k.plan.manifest(root) == p.manifest(root) for k in jobs)
            )
            self.assertEqual(a.weights, "imagenet")
            self.assertEqual(p.settings["head_weights"], [8, 4, 2, 1])
            self.assertNotIn("frozen_encoder_sha256", p.settings)
            self.assertEqual(inspect_run(j)[0], "new")
            p.directory.mkdir(parents=True)
            cfg = {
                k: getattr(a, k)
                for k in (
                    "target",
                    "size",
                    "eval_size",
                    "sampler",
                    "batch",
                    "seed",
                    "lr",
                    "weights",
                    "workers",
                    "amp",
                )
            }
            cfg["plan"] = p.settings
            record = p.directory / "run.json"

            def save():
                record.write_text(
                    json.dumps({"config": cfg, "manifest": p.manifest(root)})
                )

            save()
            with self.assertRaises(ValueError):
                inspect_run(j)
            for name in ("best.pt", "last.pt"):
                (p.directory / name).touch()
            self.assertEqual(inspect_run(j)[0], "resume")
            rows = [
                {"epoch": i, "oc_dice": 0.75, "od_dice": 0.95, "mean_dice": 0.85}
                for i in range(1, 51)
            ]
            (p.directory / "history.json").write_text(json.dumps(rows))
            self.assertEqual(inspect_run(j)[0], "reuse")
            cfg["seed"] = 100
            save()
            with self.assertRaises(ValueError):
                inspect_run(j)

    def test_pairing_and_macro_sd(self):
        rows = []
        for ds in DATASETS:
            for i, s in enumerate(SEEDS):
                for m in MODELS:
                    value = 0.8 + (0.01 * i if m == "d5" and ds == "rim" else 0)
                    rows.append(
                        {
                            "dataset": ds,
                            "model": m,
                            "seed": s,
                            "oc_dice": value,
                            "od_dice": value,
                            "mean_dice": value,
                        }
                    )
        stats, paired = aggregate(rows[::-1])
        result = next(
            r for r in stats if r["dataset"] == "macro" and r["model"] == "d5"
        )
        self.assertAlmostEqual(result["mean_dice_mean"], 0.805)
        self.assertAlmostEqual(result["mean_dice_sd"], 0.005)
        diff = next(
            r
            for r in paired
            if r["dataset"] == "macro"
            and r["difference"] == "d5-d6"
            and r["metric"] == "mean_dice"
        )
        self.assertAlmostEqual(diff["mean_pp"], 0.5)
        self.assertAlmostEqual(diff["sd_pp"], 0.5)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])
