"""D7 V7 group-wise scale fusion and six-dataset screen checks."""

import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import d7_abc_v2 as v2
import run_six_d7_v7 as screen
from d7_abc_v7 import GROUPS, GroupedAMSP, adaptation
from model import build_model, training_loss
from plan_b import arguments
from test_d6 import TinySpatial


def model(family, modules="abc"):
    torch.manual_seed(292)
    return build_model("anatodino_b", backbone=family, modules=modules)


class GroupFusionTest(unittest.TestCase):
    def test_independent_scales_and_contiguous_groups(self):
        for invalid in (0, 3, 9):
            with self.assertRaises(ValueError):
                GroupedAMSP(16, 8, groups=invalid)
        layer = GroupedAMSP(16, 8, groups=2)
        paths = [torch.randn(2, 8, 3, 5) for _ in range(4)]
        with torch.no_grad():
            weights = layer.mix(torch.cat(paths, 1))
            self.assertEqual(weights.shape, (2, 2, 4, 3, 5))
            torch.testing.assert_close(weights.sum(2), torch.ones(2, 2, 3, 5))
            self.assertGreater(weights.var(dim=-1).sum(), 0)
            layer.mix[2].weight.zero_()
            layer.mix[2].bias.copy_(torch.tensor([2., 1., 0., -1., -1., 0., 1., 2.]))
            w = torch.softmax(torch.tensor([2., 1., 0., -1.]), 0)
            left = sum(p[:, :4] * a for p, a in zip(paths, w))
            right = sum(p[:, 4:] * a for p, a in zip(paths, w.flip(0)))
            torch.testing.assert_close(layer.fuse(paths), torch.cat((left, right), 1))


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class NetworkTest(unittest.TestCase):
    def test_matches_v2_at_initialization(self):
        old = model("d7_abc_v2").eval()
        rng = torch.get_rng_state()
        new = model(screen.BACKBONE).eval()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        expected = old.state_dict()
        for key in ("decoders.3.mix.2.weight", "decoders.3.mix.2.bias"):
            expected[key] = torch.cat([expected[key]] * GROUPS, 0)
        torch.testing.assert_close(new.state_dict(), expected, rtol=0, atol=0)
        self.assertTrue(all(block.outer_residual for block in new.asim))
        self.assertFalse(hasattr(new, "adaptive_fusion"))
        skips, queries = {}, {}
        for i in range(3):
            new.asim[i].register_forward_hook(
                lambda _, args, out, i=i: skips.update({i: out})
            )
            new.reassembly[i].query.register_forward_pre_hook(
                lambda _, args, i=i: queries.update({i: args[0]})
            )
        with torch.no_grad():
            x = torch.randn(1, 3, 65, 97)
            torch.testing.assert_close(new(x), old(x), atol=1e-6, rtol=1e-5)
            for i in range(3):
                self.assertIs(queries[i], skips[i])

    def test_ds4_partial_supervision_and_group_learning(self):
        net = model(screen.BACKBONE)
        x = torch.randn(2, 3, 64, 96)
        target = torch.rand(2, 2, 64, 96).round()
        flags = torch.tensor([[False, True], [True, True]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs = net(x)
        self.assertEqual([p.shape for p in outputs], [target.shape] * 4)
        training_loss(outputs, target, flags, [8, 4, 2, 1]).backward()
        c = net.decoders[3]
        grads = c.mix[2].weight.grad.reshape(GROUPS, -1)
        self.assertTrue(grads.isfinite().all())
        self.assertTrue((grads.abs().sum(1) > 0).all())
        self.assertFalse(torch.equal(grads[0], grads[1]))
        for layer in (c.local, *c.context, c.mix[0], net.asim[0].expand,
                      net.reassembly[0].query):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
        model(screen.BACKBONE).load_state_dict(net.state_dict(), strict=True)


class ScreenTest(unittest.TestCase):
    def test_routing_and_metadata(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", screen.BACKBONE]
        for v in ("none", "a", "b", "c", "ab", "ac", "bc", "abc"):
            family = "d7" if v == "none" else screen.BACKBONE if "c" in v else "d7_abc_v2"
            self.assertEqual(arguments(opts + ["--modules", v]).backbone, family)
            info = adaptation(v)
            for key in ("skip", "upsample"):
                self.assertEqual(info[key], v2.adaptation(v)[key])
            if "c" in v:
                self.assertEqual(info["bridge"]["groups"], 8)
                self.assertEqual(info["bridge"]["channels_per_group"], 16)
            else:
                self.assertEqual(info, v2.adaptation(v))
        with self.assertRaises(ValueError):
            screen.make_job(None, "v7_ac")

    def test_read_only_controls_and_unrounded_ranks(self):
        jobs = [
            NS(code=m, plan=NS(directory=Path(ds) / m))
            for ds in screen.DATASETS for m in screen.ALL_MODELS
        ]
        args = NS(root=Path("root"), out=Path("out"), dry_run=True)
        with patch.object(screen, "prepare_matched", return_value=jobs) as prepare:
            screen.run(args)
            self.assertEqual(prepare.call_args.kwargs["reuse_only"], screen.MODELS)
            self.assertEqual(args.variants, (*screen.LABELS, "v7_abc"))
            self.assertEqual(len(args.datasets) * len(screen.MODELS), 48)
            jobs[0].code = screen.CANDIDATE
            with self.assertRaises(ValueError):
                screen.run(args)
        rows = [
            dict(dataset=d, model=m, **dict.fromkeys(screen.FOUR, 0.8))
            for d in screen.DATASETS for m in screen.ALL_MODELS
        ]
        rows[8].update(oc_dice=0.800001, od_dice=0.799999)
        rows[17].update(dict.fromkeys(screen.FOUR, 0.800001))
        scores, gaps, wins = screen.tables(rows)
        self.assertEqual((len(scores), len(gaps), len(wins)), (63, 28, 7))
        self.assertEqual(
            [r["status"] for r in gaps[:4]], ["first", "tie", "behind", "tie"]
        )
        self.assertEqual(gaps[0]["v7_abc"], 0.800001)
        self.assertAlmostEqual(gaps[0]["vs_v2_abc_pp"], 0.0001)
        self.assertFalse(wins[0]["all_four_including_ties"])
        self.assertTrue(wins[1]["all_four_strict"])
        self.assertTrue(wins[2]["all_four_including_ties"])
        self.assertFalse(wins[2]["all_four_strict"])
        with self.assertRaises(ValueError):
            screen.tables(rows[1:])
