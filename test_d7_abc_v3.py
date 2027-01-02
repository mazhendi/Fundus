"""Offline regression checks for D7 v3 against exactly matched v2 weights."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from d7_abc_v3 import VERSION, PixelBlend
from model import build_model, training_loss
from plan_b import arguments
from run_anatodino import METRICS
from run_d6 import job_for
from run_d7 import DATASETS, EXTRA
from run_d7_abc import prepare_matched, run_matched
from run_d7_abc_v3 import (
    BACKBONE,
    CHOICES,
    DEFAULT,
    make_job,
    paired_versions,
    queue_labels,
)
from test_d6 import TinySpatial


def model(family, variant):
    torch.manual_seed(292)
    return build_model("anatodino_b", backbone=family, modules=variant)


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class Network(unittest.TestCase):
    def test_remove_only_outer_skip(self):
        v2 = model("d7_abc_v2", "abc")
        v3 = model(BACKBONE, "abc")
        new = v3.state_dict()
        for key, value in v2.state_dict().items():
            self.assertTrue(torch.equal(value, new[key]), key)
        for i, channels in enumerate((64, 128, 320)):
            x = torch.randn(1, channels, 9, 11)
            self.assertTrue(v2.asim[i].outer_residual)
            self.assertFalse(v3.asim[i].outer_residual)
            torch.testing.assert_close(v2.asim[i](x), v3.asim[i](x) + x)
            with torch.no_grad():
                v3.asim[i].expand.weight.zero_()
                self.assertEqual(v3.asim[i](x).abs().max(), 0)

    def test_initial_blend_and_learnability(self):
        blend = PixelBlend(3)
        base = torch.randn(2, 3, 6, 8, requires_grad=True)
        fine = torch.randn_like(base, requires_grad=True)
        y = blend(base, fine)
        torch.testing.assert_close(y, 0.9 * base + 0.1 * fine)
        y.square().mean().backward()
        for t in (base, fine, *blend.parameters()):
            self.assertGreater(t.grad.abs().sum(), 0)
        with torch.no_grad():
            blend.gate.bias.fill_(-100)
            torch.testing.assert_close(blend(base, fine), base)
            blend.gate.bias.fill_(100)
            torch.testing.assert_close(blend(base, fine), fine)

    def test_gates_recover_exact_d7_bilinear_path(self):
        b = model(BACKBONE, "b").eval()
        base = model("d7", "none").eval()
        self.assertEqual(len(b.blend), 3)
        x = torch.randn(1, 3, 65, 97)
        with torch.no_grad():
            for gate in b.blend:
                gate.gate.bias.fill_(-100)
            torch.testing.assert_close(b(x), base(x), atol=0, rtol=0)

    def test_all_switches_and_masked_ds4(self):
        x = torch.randn(2, 3, 64, 96)
        mask = torch.rand(2, 2, 64, 96).round()
        valid = torch.tensor([[False, True], [True, True]])
        for v in CHOICES:
            with self.subTest(v=v):
                net = model(BACKBONE, v)
                self.assertEqual(hasattr(net, "asim"), "a" in v)
                self.assertEqual(hasattr(net, "blend"), "b" in v)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    outs = net(x)
                self.assertEqual([o.shape for o in outs], [mask.shape] * 4)
                loss = training_loss(outs, mask, valid, [8, 4, 2, 1])
                loss.backward()
                for name, param in net.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(param.grad.isfinite().all(), name)
                with torch.no_grad():
                    self.assertEqual(net.eval()(x).shape, mask.shape)


class Queue(unittest.TestCase):
    def test_reuse_and_paths(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", BACKBONE, "--modules"]
        self.assertEqual(arguments(opts + ["none"]).backbone, "d7")
        self.assertEqual(arguments(opts + ["c"]).backbone, "d7_abc_v2")
        labels, frozen = queue_labels(DEFAULT)
        self.assertEqual(DEFAULT, ("a", "b", "ab", "abc"))
        self.assertEqual(frozen, {"d7_v2_" + v for v in ("a", "b", "c", "ab", "abc")})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "six.json").write_text(
                json.dumps({"crop": "test", "usable": {"origa": 12}})
            )
            for part in ("image", "mask"):
                folder = root / "origa" / "ROIs" / part
                folder.mkdir(parents=True)
                for i in range(12):
                    Image.new("L", (32, 32)).save(folder / f"{i}.png")
            ctrl = job_for(root, root / "out", "origa", 292, "d7")
            paths = {ctrl.plan.directory}
            for label in labels:
                job = make_job(ctrl, label)
                self.assertEqual(job.plan.manifest(root), ctrl.plan.manifest(root))
                self.assertEqual(job.plan.settings["head_weights"], [8, 4, 2, 1])
                self.assertFalse(job.args.test)
                self.assertEqual(
                    VERSION in job.plan.directory.parts, label.startswith("v3_")
                )
                paths.add(job.plan.directory)
            self.assertEqual(len(paths), 10)

    def test_missing_v2_control_cannot_trigger_retraining(self):
        from types import SimpleNamespace as NS

        p = NS(
            settings={"protocol": "B1-full4475"},
            directory="missing",
            train=[],
            validation=[],
            test=[],
        )
        ctrl = NS(code="d7", args=None, plan=p, label="d7")
        old = NS(code="d7_v2_a", plan=p, label="v2")
        with (
            patch("run_d7_abc.job_for", return_value=ctrl),
            patch("run_d7_abc.check_baseline"),
            patch("run_d7_abc.checkpoint"),
            patch("run_d7_abc.inspect_run", side_effect=[("reuse", []), ("new", [])]),
            self.assertRaisesRegex(ValueError, "D7_V2_A"),
        ):
            prepare_matched(
                None,
                None,
                ["g1020"],
                ["v2_a"],
                lambda *_: old,
                reuse_only={old.code},
            )
        args = NS(dry_run=False, report_only=True)
        with (
            patch("run_d7_abc.inspect_run", return_value=("new", [])),
            patch("run_d7_abc.launch") as launch,
        ):
            with self.assertRaisesRegex(ValueError, "report-only"):
                run_matched(args, [old], BACKBONE, reuse_only={old.code})
            launch.assert_not_called()

    def test_same_variant_deltas_include_iou(self):
        rows = []
        for ds, delta in zip(DATASETS, [0.01, -0.004]):
            for v in DEFAULT:
                for ver, inc in [("v2", 0), ("v3", delta)]:
                    row = {k: 0.6 + inc for k in (*METRICS, *EXTRA, "oc_iou", "od_iou")}
                    row.update(model=f"d7_{ver}_{v}", dataset=ds)
                    rows.append(row)
        pairs = paired_versions(rows, DATASETS, DEFAULT)
        self.assertEqual(len(pairs), 12)
        for row in pairs:
            self.assertEqual(row["v2_oc_iou"], 0.6)
            if row["dataset"] == "macro":
                self.assertAlmostEqual(row["delta_oc_iou_pp"], 0.3)
                self.assertAlmostEqual(row["delta_od_dice_pp"], 0.3)
                self.assertAlmostEqual(row["delta_oc_assd"], 0.003)


if __name__ == "__main__":
    unittest.main()
