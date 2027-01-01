"""CPU checks for screening, the four objectives, promotion and resuming."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import run_abc_search as run
from abc_reliability import replay, select_cap
from abc_search_space import DEFAULT, SPACE
from model import model_from_plan, training_loss
from test_d6 import TinySpatial


def histories(reverse=False):
    data = {}
    for d in run.DATASETS:
        for i, m in enumerate(run.MODELS):
            history = []
            for e in range(1, 51):
                x = 0.9 + i / 100 if e >= 45 else 0.7 + (-i if reverse else i) / 100
                history.append({"epoch": e, "oc_dice": x, "od_dice": x, "mean_dice": x})
            data[d, m] = history
    return data


class Replay(unittest.TestCase):
    def test_reliable_or_reversed(self):
        self.assertEqual(select_cap(replay(histories())), 10)
        self.assertEqual(select_cap(replay(histories(True))), 50)

    def test_four_metrics_veto_dice(self):
        scores = {
            (d, m): [0.9 - i / 100] * 4
            for d in run.DATASETS
            for i, m in enumerate(run.MODELS)
        }
        self.assertEqual(select_cap(replay(histories(), scores)), 50)

    def test_flat_and_incomplete(self):
        data = histories()
        for key in data:
            data[key] = data[run.SCREEN[0], "d7"]
        self.assertEqual(select_cap(replay(data)), 50)
        data.popitem()
        with self.assertRaises(ValueError):
            replay(data)

    def test_balanced_ranking(self):
        ref = [0.89, 0.8, 0.97, 0.95]
        self.assertLess(run.balance([0.9, 0.81, 0.96, 0.94], ref), 0)
        self.assertGreater(run.balance([0.90, 0.81, 0.98, 0.96], ref), 0)


@patch("spatial_backbones.MiTSpatial", TinySpatial)
class Space(unittest.TestCase):
    def net(self, params=None, variant="abc"):
        torch.manual_seed(292)
        plan = {
            "model": "anatodino_b",
            "backbone": "d7_abc_v2" if variant != "none" else "d7",
            "modules": variant,
        }
        if params is not None:
            plan["abc_search"] = params
        return model_from_plan(plan)

    def test_reference_matches_v2(self):
        ref, net = self.net(), self.net(DEFAULT)
        x = torch.randn(1, 3, 64, 64)
        torch.testing.assert_close(ref.state_dict(), net.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(net.eval()(x), ref.eval()(x), atol=0, rtol=0)

    def test_configured_forward_backward_and_reload(self):
        params = {k: v[-1] for k, v in SPACE.items()}
        net = self.net(params)
        logits = net(torch.randn(2, 3, 64, 96))
        self.assertEqual(len(logits), 4)
        self.assertIsInstance(net.asim[0], torch.nn.Identity)
        self.assertEqual(net.decoders[3].pools, (8, 4, 2))
        self.assertTrue(net.raw_query)
        valid = torch.tensor([[0.0, 1.0], [0.8, 1.0]])
        for z in logits:
            z.retain_grad()
        training_loss(
            logits, torch.zeros_like(logits[0]), valid, [8, 8, 4, 2]
        ).backward()
        for z in logits:
            self.assertEqual(z.grad[0, 0].abs().max(), 0)
            self.assertGreater(z.grad[0, 1].abs().max(), 0)
        self.net(params).load_state_dict(net.state_dict(), strict=True)
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
            )
        )

    def test_other_ablations(self):
        for v in ("none", "a", "b", "c", "ab", "ac", "bc"):
            net = self.net(dict(DEFAULT, c_groups=4, b_attention=0.75), v)
            self.assertEqual(hasattr(net, "blend"), "b" in v)
            self.assertEqual(hasattr(net, "asim"), "a" in v)
            self.assertEqual(hasattr(net.decoders[3], "groups"), "c" in v)


class Queue(unittest.TestCase):
    def test_optuna_and_resume(self):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        calls = []

        def fake(args, pool, params, datasets, cap):
            calls.append((tuple(datasets), cap))
            return [
                dict(
                    dataset=d,
                    model="search_abc",
                    **{k: 0.8 + params["a_cutoff"] / 10 for k in run.FOUR},
                )
                for d in datasets
            ]

        controls = [
            dict(dataset=d, model=m, **{k: 0.8 for k in run.FOUR})
            for d, m in histories()
        ]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(run, "run_batch", fake),
        ):
            args = SimpleNamespace(
                dest=Path(folder), trials=8, full_trials=5, confirm=False
            )
            run.pipeline(args, None, histories(), controls, 10)
            self.assertEqual(calls.count((run.SCREEN, 10)), 8)
            self.assertEqual(calls.count((run.SCREEN, 50)), 5)
            self.assertEqual(calls.count((run.ADDITIONAL, 50)), 2)
            before = json.loads((args.dest / "best.json").read_text())
            self.assertEqual(set(before["params"]), set(SPACE))
            run.pipeline(args, None, histories(), controls, 10)
            self.assertEqual(calls.count((run.SCREEN, 10)), 8)
            self.assertEqual(before, json.loads((args.dest / "best.json").read_text()))

    def test_cap_must_preserve_trajectory(self):
        with self.assertRaises(ValueError):
            run.fit(SimpleNamespace(epochs=50), "cpu", stop_after=51)


class FinalStage(unittest.TestCase):
    def test_confirmation_locks_recipe_for_all_eight_subsets(self):
        import csv

        def fake(args, pool, params, datasets, cap, seed, variant):
            self.assertEqual(params, DEFAULT)
            self.assertEqual(cap, 50)
            return [
                dict(
                    dataset=d,
                    model="search_" + variant,
                    seed=seed,
                    **{k: 0.9 if variant == "abc" else 0.8 for k in run.FOUR},
                )
                for d in datasets
            ]

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(run, "run_batch", fake),
        ):
            args = SimpleNamespace(dest=Path(folder))
            run.confirm(args, None, DEFAULT)
            with (args.dest / "matched_seed_means.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 48)
            self.assertEqual(
                [r["variant"] for r in rows if r["all_four_strict"] == "True"],
                ["abc"] * 6,
            )

    def test_interrupted_study_reuses_pending_trial_and_avoids_new_draws(self):
        import optuna

        attempts = []

        def fake(args, pool, params, datasets, cap):
            attempts.append(params.copy())
            if len(attempts) == 1:
                raise RuntimeError("interrupted")
            return [
                dict(dataset=d, model="search_abc", **{k: 0.8 for k in run.FOUR})
                for d in datasets
            ]

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(run, "run_batch", fake),
        ):
            args = SimpleNamespace(dest=Path(folder))
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run.search(args, None, 50, 5, [0.8] * 2, [0.8] * 4)
            top = run.search(args, None, 50, 5, [0.8] * 2, [0.8] * 4)
            self.assertEqual(attempts[0], attempts[1])
            self.assertEqual(len(attempts), 6)
            self.assertEqual(len(top), 5)
