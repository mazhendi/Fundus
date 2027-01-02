"""Offline DWIM operator, wiring and six-cohort reporting tests."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import run_six_dwim as queue
from d7_abc_v2 import AMSP, AdaptiveUpsample
from d7_dwim import DWIM, DirectionalPair, dwt, idwt
from model import model_from_plan, training_loss
from plan_b import arguments
from test_d6 import TinySpatial
from test_six_d7_v2 import scores


class Wavelet(unittest.TestCase):
    def test_direction_and_inverse(self):
        x = torch.tensor([[[[1.0, 1.0], [-1.0, -1.0]]]])
        for j, signal in enumerate((torch.ones_like(x), x, x.mT, x * x.mT)):
            self.assertEqual(
                [t.item() for t in dwt(signal)], [2.0 * (k == j) for k in range(4)]
            )
        for h, w in [(8, 10), (7, 9), (8, 7), (1, 1)]:
            x = torch.randn(2, 5, h, w, requires_grad=True)
            y = idwt(*dwt(x))[..., :h, :w]
            torch.testing.assert_close(x, y)
            y.sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_cross_gains_keep_signs(self):
        pair = DirectionalPair(1, (1, 7))
        pair.low, pair.detail = nn.Identity(), nn.Identity()
        l, h = -torch.ones(1, 1, 2, 3), torch.full((1, 1, 2, 3), 2.0)
        torch.testing.assert_close(pair(l, h), (l, h))
        with torch.no_grad():
            pair.gate.weight[0, 1] = 1
            pair.gate.weight[1, 0] = -1
        torch.testing.assert_close(
            pair(l, h), (2 * l * h.abs().sigmoid(), 2 * h * (-l.abs()).sigmoid())
        )

    def test_no_identity_bypass(self):
        m = DWIM(16)
        for pair, k in zip(m.pairs, ((1, 7), (7, 1), (3, 3)), strict=True):
            for path in (pair.low, pair.detail):
                self.assertEqual((path[0].kernel_size, path[0].groups), (k, 4))
        nn.init.zeros_(m.expand.weight)
        x = torch.randn(1, 16, 11, 13)
        torch.testing.assert_close(m(x), torch.zeros_like(x))


class Matched(unittest.TestCase):
    def test_cli_reuses_v2_without_a(self):
        for v in ("none", "b", "c", "bc", *queue.VARIANTS):
            opts = [
                "root",
                "--model",
                "anatodino_b",
                "--backbone",
                queue.BACKBONE,
                "--modules",
                v,
            ]
            expected = (
                "d7" if v == "none" else queue.BACKBONE if "a" in v else "d7_abc_v2"
            )
            self.assertEqual(arguments(opts).backbone, expected)

    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_shared_initialization_and_query(self):
        for v in queue.VARIANTS:
            cfg = {
                "model": "anatodino_b",
                "backbone": queue.BACKBONE,
                "modules": v,
                "head_weights": [8, 4, 2, 1],
            }
            torch.manual_seed(292)
            ref = model_from_plan(dict(cfg, backbone="d7_abc_v2")).state_dict()
            rng = torch.get_rng_state()
            torch.manual_seed(292)
            net = model_from_plan(cfg)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(len(net.dwim), 3)
            self.assertFalse(hasattr(net, "asim"))
            self.assertEqual(isinstance(net.decoders[3], AMSP), "c" in v)
            self.assertEqual(
                sum(isinstance(m, AdaptiveUpsample) for m in net.modules()),
                3 if "b" in v else 0,
            )
            for name, t in net.state_dict().items():
                if not name.startswith("dwim."):
                    self.assertTrue(torch.equal(t, ref[name]), name)
            skips, queries = [], []
            for m in net.dwim:
                m.register_forward_hook(lambda _, x, y, out=skips: out.append(y))
            for b in getattr(net, "reassembly", []):
                b.query.register_forward_pre_hook(
                    lambda _, x, out=queries: out.append(x[0])
                )
            with torch.no_grad():
                z = net(torch.randn(1, 3, 64, 96))
            self.assertEqual([t.shape for t in z], [(1, 2, 64, 96)] * 4)
            if "b" in v:
                self.assertEqual(len(queries), 3)
                for q, s in zip(queries, skips, strict=True):
                    self.assertIs(q, s)

    @patch("spatial_backbones.MiTSpatial", TinySpatial)
    def test_amp_masked_loss_and_reload(self):
        cfg = {
            "model": "anatodino_b",
            "backbone": queue.BACKBONE,
            "modules": "abc",
            "head_weights": [8, 4, 2, 1],
        }
        m = model_from_plan(cfg)
        x = torch.randn(2, 3, 64, 96)
        y = torch.rand(2, 2, 64, 96).round()
        valid = torch.tensor([[False, True], [True, True]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z = m(x)
        loss = training_loss(z, y, valid, cfg["head_weights"])
        y = y.clone()
        y[0, 0] = 1 - y[0, 0]
        torch.testing.assert_close(
            loss, training_loss(z, y, valid, cfg["head_weights"])
        )
        loss.backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
        copy = model_from_plan(cfg)
        copy.load_state_dict(m.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(m.eval()(x), copy.eval()(x))

    def test_paired_reports(self):
        old = [dict(r, seed=292, n=8, oc_valid=7, od_valid=8) for r in scores()]
        new = [
            dict(
                r, model=queue.REPLACE[r["model"]], epochs=50, oc_iou=r["oc_iou"] + 0.02
            )
            for r in old
            if r["model"] in queue.REPLACE
        ]
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)

            def read(name):
                with (dest / (name + ".csv")).open() as f:
                    return list(csv.DictReader(f))

            queue.report(dest, old, new[::-1])
            self.assertEqual(len(read("ablation")), 72)
            self.assertEqual(len(read("abc_ranks")), 56)
            self.assertEqual(len(read("vs_v2")), 28)
            for row in read("vs_v2"):
                self.assertAlmostEqual(float(row["delta_oc_iou_pp"]), 2)
            self.assertEqual(
                {r["reference"] for r in read("marginal")},
                {"d7_v2_bc", "d7_dwim_ac", "d7_dwim_ab"},
            )
            for broken in (new[:-1], new + new[:1], [dict(new[0], seed=293), *new[1:]]):
                with self.assertRaises(ValueError):
                    queue.report(dest, old, broken)
