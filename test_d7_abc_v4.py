"""Regression checks for the raw-query experiment and its historical controls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from d7_abc_v2 import AMSP
from d7_abc_v4 import VERSION
from model import build_model, training_loss
from plan_b import arguments
from run_anatodino import METRICS
from run_d6 import job_for
from run_d7 import DATASETS, EXTRA
from run_d7_abc_v4 import BACKBONE, LABELS, REUSE_ONLY, contrasts, make_job
from test_d6 import TinySpatial


def model(family, variant):
    torch.manual_seed(292)
    return build_model("anatodino_b", backbone=family, modules=variant)


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class Routing(unittest.TestCase):
    def test_query_and_fusion_inputs_at_every_level(self):
        x = torch.randn(1, 3, 65, 97)
        for family in ("d7_abc_v2", "d7_abc_v3", BACKBONE):
            net = model(family, "abc").eval()
            queries, fused = {}, {}
            for i in range(3):
                net.reassembly[i].query.register_forward_pre_hook(
                    lambda _, args, i=i, store=queries: store.update({i: args[0]})
                )
                net.decoders[i].register_forward_pre_hook(
                    lambda _, args, i=i, store=fused: store.update({i: args[0]})
                )
            with torch.no_grad():
                raw = net.spatial(x)
                self.assertEqual(net(x).shape, (1, 2, 65, 97))
                for i in range(3):
                    filtered = net.asim[i](raw[i])
                    self.assertFalse(torch.equal(raw[i], filtered))
                    expected = raw[i] if family == BACKBONE else filtered
                    torch.testing.assert_close(queries[i], expected)
                    torch.testing.assert_close(
                        fused[i][:, : filtered.shape[1]], filtered
                    )

    def test_no_new_parameters_or_gate(self):
        for v in ("ab", "abc"):
            net = model(BACKBONE, v)
            original = model("d7_abc_v2", v)
            self.assertFalse(hasattr(net, "blend"))
            self.assertTrue(all(not block.outer_residual for block in net.asim))
            self.assertEqual(isinstance(net.decoders[3], AMSP), v == "abc")
            torch.testing.assert_close(
                net.state_dict(), original.state_dict(), rtol=0, atol=0
            )

    def test_ds4_partial_labels_and_both_gradient_paths(self):
        x = torch.randn(2, 3, 64, 96)
        mask = torch.rand(2, 2, 64, 96).round()
        valid = torch.tensor([[False, True], [True, True]])
        for v in ("ab", "abc"):
            net = model(BACKBONE, v)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                outputs = net(x)
            self.assertEqual([out.shape for out in outputs], [mask.shape] * 4)
            training_loss(outputs, mask, valid, [8, 4, 2, 1]).backward()
            for a, b in zip(net.asim, net.reassembly, strict=True):
                for weight in (a.expand.weight, b.query.weight, b.key.weight):
                    self.assertTrue(weight.grad.isfinite().all())
                    self.assertGreater(weight.grad.abs().sum().item(), 0)


class Queue(unittest.TestCase):
    def test_aliases(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", BACKBONE]
        for v, family in {
            "none": "d7",
            "a": "d7_abc_v3",
            "ac": "d7_abc_v3",
            "b": "d7_abc_v2",
            "c": "d7_abc_v2",
            "bc": "d7_abc_v2",
            "ab": BACKBONE,
            "abc": BACKBONE,
        }.items():
            self.assertEqual(arguments(opts + ["--modules", v]).backbone, family)

    def test_only_ab_and_abc_are_new(self):
        self.assertEqual(DATASETS, ("g1020", "origa"))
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
            jobs = [make_job(ctrl, label) for label in LABELS]
            self.assertEqual(len({j.plan.directory for j in [ctrl, *jobs]}), 10)
            self.assertEqual(
                {j.code for j in jobs} - REUSE_ONLY, {"d7_v4_ab", "d7_v4_abc"}
            )
            self.assertEqual(len(REUSE_ONLY), 7)
            for j in jobs:
                self.assertFalse(j.args.test)
                self.assertEqual(j.plan.settings["head_weights"], [8, 4, 2, 1])
                self.assertEqual(j.plan.manifest(root), ctrl.plan.manifest(root))
                new = j.code not in REUSE_ONLY
                self.assertEqual(VERSION in j.plan.directory.parts, new)
                if new:
                    up = j.plan.settings["adaptation"]["upsample"]
                    self.assertEqual(up["query_source"], "raw_encoder")
                    self.assertNotIn("blend", up)
            with self.assertRaises(ValueError):
                make_job(ctrl, "v4_ac")

    def test_contrasts_macro_direction_and_units(self):
        rows = []
        for ds in DATASETS:
            for label in LABELS:
                value = 0.5
                if label == "v4_abc":
                    value += 0.03 if ds == "g1020" else -0.01
                metrics = dict.fromkeys((*METRICS, *EXTRA, "oc_iou", "od_iou"), value)
                rows.append(dict(dataset=ds, model="d7_" + label, **metrics))
        results = contrasts(rows, DATASETS)
        self.assertEqual(len(results), 21)
        self.assertTrue(all(row.keys() == results[0].keys() for row in results))
        row = next(
            r
            for r in results
            if r["reference"] == "d7_v4_ab" and r["dataset"] == "macro"
        )
        self.assertEqual(row["model"], "d7_v4_abc")
        self.assertAlmostEqual(row["delta_oc_iou_pp"], 1)
        self.assertAlmostEqual(row["delta_od_dice_pp"], 1)
        self.assertAlmostEqual(row["delta_oc_assd"], 0.01)
