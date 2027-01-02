"""Offline checks for parallel raw queries, fusion, and read-only controls."""

import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import run_six_d7_v6 as screen
from d7_abc_v6 import AdaptiveFusion, adaptation
from model import build_model, training_loss
from plan_b import arguments
from test_d6 import TinySpatial


def model(family, modules="abc"):
    torch.manual_seed(292)
    return build_model("anatodino_b", backbone=family, modules=modules)


class FusionTest(unittest.TestCase):
    def test_neutral_start_and_complementary_spatial_weights(self):
        layer = AdaptiveFusion(320, 256)
        x, u = torch.ones(1, 320, 2, 3), torch.ones(1, 256, 2, 3)
        x[:, :, 0] = 2
        with torch.no_grad():
            torch.testing.assert_close(
                layer(x, u), torch.cat((x, u), 1), atol=0, rtol=0
            )
            layer.logits[0].weight.zero_()
            layer.logits[0].bias.zero_()
            layer.logits[0].weight[0, 0] = 1
            layer.logits[-1].weight[0, 0] = 1
            left, right = layer(x, u).split([320, 256], dim=1)
            g = left[:, :1] / x[:, :1]
            torch.testing.assert_close(right[:, :1] / u[:, :1], 2 - g)
            self.assertGreater(g[0, 0, 0, 0], g[0, 0, 1, 0])


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class Network(unittest.TestCase):
    def test_shared_weights_rng_and_switches(self):
        for variant in ("a", "b", "c", "ab", "ac", "bc", "abc"):
            old = model("d7_abc_v2", variant)
            rng = torch.get_rng_state()
            new = model(screen.BACKBONE, variant)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertEqual(hasattr(new, "adaptive_fusion"), "b" in variant)
            common = {
                k: t
                for k, t in new.state_dict().items()
                if not k.startswith("adaptive_fusion.")
            }
            torch.testing.assert_close(common, old.state_dict(), rtol=0, atol=0)
            if "a" in variant:
                self.assertTrue(all(block.outer_residual for block in new.asim))

    def test_raw_queries_and_spectral_skips_reach_all_three_levels(self):
        net = model(screen.BACKBONE).eval()
        x = torch.randn(1, 3, 65, 97)
        queries, skips = {}, {}
        for i in range(3):
            net.reassembly[i].query.register_forward_pre_hook(
                lambda _, args, i=i: queries.update({i: args[0]})
            )
            net.adaptive_fusion[i].register_forward_pre_hook(
                lambda _, args, i=i: skips.update({i: args[0]})
            )
        with torch.no_grad():
            raw = net.spatial(x)
            self.assertEqual(net(x).shape, (1, 2, 65, 97))
            for i in range(3):
                torch.testing.assert_close(queries[i], raw[i])
                torch.testing.assert_close(skips[i], net.asim[i](raw[i]))
                self.assertFalse(torch.equal(queries[i], skips[i]))

    def test_four_heads_partial_labels_and_fusion_gradients(self):
        net = model(screen.BACKBONE)
        x = torch.randn(2, 3, 64, 96)
        target = torch.rand(2, 2, 64, 96).round()
        flags = torch.tensor([[False, True], [True, True]])
        optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                outputs = net(x)
            self.assertEqual([p.shape for p in outputs], [target.shape] * 4)
            training_loss(outputs, target, flags, [8, 4, 2, 1]).backward()
            for a, b, f in zip(
                net.asim, net.reassembly, net.adaptive_fusion, strict=True
            ):
                for layer in (a.expand, b.query, b.key, f.logits[-1], f.logits[0]):
                    grad = layer.weight.grad
                    self.assertTrue(grad.isfinite().all())
                    self.assertEqual(
                        bool(grad.abs().sum()), step > 0 or layer is not f.logits[0]
                    )
            optimizer.step()


class ScreenTest(unittest.TestCase):
    def test_paths_and_protocol(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", screen.BACKBONE]
        for v in ("none", "a", "b", "c", "ab", "ac", "bc", "abc"):
            family = (
                "d7" if v == "none" else screen.BACKBONE if "b" in v else "d7_abc_v2"
            )
            self.assertEqual(arguments(opts + ["--modules", v]).backbone, family)
        self.assertEqual(adaptation("abc")["upsample"]["query"], "raw_encoder")
        with self.assertRaises(ValueError):
            screen.make_job(None, "v6_ab")

    def test_fixed_queue_and_ranks(self):
        jobs = [
            NS(code=m, plan=NS(directory=Path(ds) / m))
            for ds in screen.DATASETS
            for m in screen.ALL_MODELS
        ]
        args = NS(root=Path("root"), out=Path("out"), dry_run=True)
        with patch.object(screen, "prepare_matched", return_value=jobs) as prepare:
            screen.run(args)
            self.assertEqual(prepare.call_args.kwargs["reuse_only"], screen.MODELS)
            self.assertEqual(args.variants, (*screen.LABELS, "v6_abc"))
            self.assertEqual(len(args.datasets) * len(screen.MODELS), 48)
            jobs[0].code = screen.CANDIDATE
            with self.assertRaises(ValueError):
                screen.run(args)
        rows = [
            dict(dataset=d, model=m, **dict.fromkeys(screen.FOUR, 0.8))
            for d in screen.DATASETS
            for m in screen.ALL_MODELS
        ]
        rows[8].update(oc_dice=0.800001, od_dice=0.799999)
        scores, gaps, wins = screen.tables(rows)
        self.assertEqual((len(scores), len(gaps), len(wins)), (63, 28, 7))
        self.assertEqual(
            [r["status"] for r in gaps[:4]], ["first", "tie", "behind", "tie"]
        )
        self.assertEqual(gaps[0]["v6_abc"], 0.800001)
        self.assertAlmostEqual(gaps[0]["vs_v2_abc_pp"], 0.0001)
        self.assertFalse(wins[0]["all_four_including_ties"])
        self.assertTrue(wins[1]["all_four_including_ties"])
        self.assertFalse(wins[1]["all_four_strict"])
        with self.assertRaises(ValueError):
            screen.tables(rows[1:])
