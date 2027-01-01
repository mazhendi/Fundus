"""Offline equivalence, task isolation and six-dataset V8 screening tests."""

import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import d7_abc_v2 as v2
import run_six_d7_v8 as screen
from d7_abc_v8 import SplitConv2, adaptation
from model import build_model, training_loss
from plan_b import arguments
from test_d6 import TinySpatial


def model(family=screen.BACKBONE, modules="abc"):
    torch.manual_seed(292)
    return build_model("anatodino_b", backbone=family, modules=modules)


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class SplitD1Test(unittest.TestCase):
    def test_same_initial_weights_four_outputs_and_rng_as_v2(self):
        ref = model("d7_abc_v2")
        rng = torch.get_rng_state()
        net = model()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(net.heads[0].groups, 2)
        split = net.decoders[0][1]
        for oc, od in zip(split.oc.parameters(), split.od.parameters(), strict=True):
            self.assertNotEqual(oc.data_ptr(), od.data_ptr())
        expected = {}
        for name, tensor in ref.state_dict().items():
            if name.startswith("decoders.0.1."):
                for task in ("oc", "od"):
                    expected[name.replace(".0.1.", f".0.1.{task}.", 1)] = tensor
            else:
                expected[name] = tensor
        torch.testing.assert_close(net.state_dict(), expected, rtol=0, atol=0)

        def count(m):
            return sum(p.numel() for p in m.parameters())

        self.assertEqual(count(net) - count(ref), 36992)
        with torch.no_grad():
            x = torch.randn(2, 3, 65, 97)
            outputs = net(x)
            self.assertEqual([o.shape for o in outputs], [(2, 2, 65, 97)] * 4)
            torch.testing.assert_close(outputs, ref(x), rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                net.eval()(x), ref.eval()(x), rtol=1e-5, atol=1e-6
            )

    def test_single_task_gradients_and_shared_path(self):
        net = model()
        split = net.decoders[0][1]
        x = torch.randn(2, 3, 64, 96)
        y = torch.rand(2, 2, 64, 96).round()
        for idx, (active, other) in enumerate(
            ((split.oc, split.od), (split.od, split.oc))
        ):
            valid = torch.zeros(2, 2, dtype=torch.bool)
            valid[:, idx] = True
            net.zero_grad(set_to_none=True)
            training_loss(net(x), y, valid, [8, 4, 2, 1]).backward()
            for p in active.parameters():
                self.assertGreater(p.grad.abs().sum(), 0)
            for p in other.parameters():
                self.assertEqual(p.grad.abs().sum(), 0)
            self.assertEqual(net.heads[0].weight.grad[1 - idx].abs().sum(), 0)
            for layer in (
                net.decoders[0][0][0],
                net.asim[0].expand,
                net.reassembly[0].query,
                net.decoders[3].local,
            ):
                self.assertGreater(layer.weight.grad.abs().sum(), 0)

    def test_amp_partial_labels_strict_reload_and_branch_independence(self):
        net = model()
        x = torch.randn(2, 3, 64, 96)
        y = torch.rand(2, 2, 64, 96).round()
        valid = torch.tensor([[False, True], [True, True]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs = net(x)
        training_loss(outputs, y, valid, [8, 4, 2, 1]).backward()
        for head in net.heads:
            self.assertTrue(head.weight.grad.isfinite().all())
            self.assertGreater(head.weight.grad.abs().sum(), 0)
        torch.optim.SGD(net.parameters(), lr=0.01).step()
        copy = model().eval()
        copy.load_state_dict(net.state_dict(), strict=True)
        with torch.no_grad():
            base = net.eval()(x)
            torch.testing.assert_close(copy(x), base)
            copy.decoders[0][1].oc[1].bias.add_(1)
            modified = copy(x)
            torch.testing.assert_close(modified[:, 1], base[:, 1], rtol=0, atol=0)
            self.assertFalse(torch.equal(modified[:, 0], base[:, 0]))

    def test_split_is_present_even_without_abc(self):
        opts = ["root", "--model", "anatodino_b", "--backbone", screen.BACKBONE]
        for modules in ("none", "a", "b", "c", "ab", "ac", "bc", "abc"):
            args = arguments(opts + ["--modules", modules])
            self.assertEqual(args.backbone, screen.BACKBONE)
            for key in ("skip", "upsample", "bridge"):
                self.assertEqual(adaptation(modules)[key], v2.adaptation(modules)[key])
        self.assertIsInstance(model(modules="none").decoders[0][1], SplitConv2)
        self.assertEqual(arguments(opts).modules, "abc")


class ScreenTest(unittest.TestCase):
    def test_screen_and_rankings(self):
        with self.assertRaises(ValueError):
            screen.make_job(None, "v8_ab")
        jobs = [
            NS(code=m, plan=NS(directory=Path(ds) / m))
            for ds in screen.DATASETS
            for m in screen.ALL_MODELS
        ]
        args = NS(root=Path("root"), out=Path("out"), dry_run=True)
        with patch.object(screen, "prepare_matched", return_value=jobs) as prepare:
            screen.run(args)
            self.assertEqual(prepare.call_args.kwargs["reuse_only"], screen.MODELS)
            self.assertEqual(args.variants, (*screen.LABELS, "v8_abc"))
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
        rows[17].update(dict.fromkeys(screen.FOUR, 0.800001))
        scores, gaps, wins = screen.tables(rows)
        self.assertEqual((len(scores), len(gaps), len(wins)), (63, 28, 7))
        self.assertEqual(
            [r["status"] for r in gaps[:4]], ["first", "tie", "behind", "tie"]
        )
        self.assertEqual(gaps[0]["v8_abc"], 0.800001)
        self.assertAlmostEqual(gaps[0]["vs_v2_abc_pp"], 0.0001)
        self.assertFalse(wins[0]["all_four_including_ties"])
        self.assertTrue(wins[1]["all_four_strict"])
        self.assertTrue(wins[2]["all_four_including_ties"])
        self.assertFalse(wins[2]["all_four_strict"])
        with self.assertRaises(ValueError):
            screen.tables(rows[1:])
