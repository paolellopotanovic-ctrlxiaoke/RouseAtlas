import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rouseatlas.context import canonical, domain_templates, observed_backbone
from rouseatlas.data import demo, load, manifest
from rouseatlas.engine import loss, observe, sample, wasserstein
from rouseatlas.geometry import center, dct, energy, idct, rotations
from rouseatlas.matrix import controlled
from rouseatlas.model import Config, EnsemblePosterior
from rouseatlas.observations import features
from rouseatlas.probes import nnpu


class Geometry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_dct_and_precision(self):
        for n in (4, 11, 16):
            x = torch.randn(3, n, 3)
            torch.testing.assert_close(idct(dct(x)), x)
            dense = (
                3
                / 3.8**2
                * (x.diff(dim=1).square().sum() + center(x).square().sum() / n**2)
                / (3 * n)
            )
            torch.testing.assert_close(energy(x, "screened"), dense)
            torch.testing.assert_close(energy(x + 19, "rouse"), energy(x, "rouse"))

    def test_split_mass_and_mask(self):
        x = torch.randn(5, 9, 3)
        mask = torch.ones(5, 9, dtype=torch.bool)
        mask[0, 3] = False
        x[0, 3] = float("nan")
        weights = torch.tensor([0.1, 0.2, 0.3, 0.1, 0.3])
        a = features(x, mask, weights, "cov", 0.25)
        b = features(
            x.repeat_interleave(2, 0),
            mask.repeat_interleave(2, 0),
            weights.repeat_interleave(2) / 2,
            "cov",
            0.25,
        )
        for v, w in zip(a, b):
            torch.testing.assert_close(v, w)
            self.assertTrue(v.isfinite().all())
        for v, w in zip(
            features(x, mask, weights, "single"), features(x, mask, weights, "repeat64")
        ):
            torch.testing.assert_close(v, w)

    def test_domain_isolation(self):
        x = torch.randn(14, 3)
        ids = torch.tensor([1] * 5 + [0] * 3 + [2] * 6)
        transformed = x.clone()
        transformed[ids == 2] = x[ids == 2] @ rotations(1, x.device)[0] + 10
        torch.testing.assert_close(
            domain_templates(x, ids, False),
            domain_templates(transformed, ids, False),
            atol=2e-5,
            rtol=1e-4,
        )
        self.assertEqual(observed_backbone(x, 0, False, True).count_nonzero(), 0)
        with self.assertRaises(ValueError):
            canonical(torch.zeros(8, 3))

    def test_group_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.csv"
            p.write_text("group,split,path\ng,train,a\ng,test,b\n")
            with self.assertRaises(ValueError):
                manifest(p)

    def test_posterior(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture"
            demo(path)
            s = load(path / "walk-0.npz", "cpu")
            m = EnsemblePosterior(Config(width=16, core=1, loops=2, communicate=True))
            value = loss(m, s, 4, 3, 1)
            value.backward()
            self.assertTrue(torch.isfinite(value))
            obs = observe(s, torch.arange(4), "cov")
            x = center(s["ca"][:3])

            def run(v):
                return m(s["seq_target"], s["source_ff_id"], obs, v, torch.tensor(0.5))[
                    -1
                ][0]

            r = rotations(1, x.device)[0]
            torch.testing.assert_close(run(x @ r), run(x) @ r, rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(run(x.flip([0])), run(x).flip([0]))
            pred, _ = sample(m, s, obs, 3, 4)
            self.assertTrue(pred.isfinite().all())
            torch.testing.assert_close(
                pred.mean(1), torch.zeros(3, 3), atol=2e-5, rtol=0
            )
            independent = EnsemblePosterior(
                Config(width=16, core=1, loops=2, communicate=False)
            )

            def independent_output(v):
                return independent(
                    s["seq_target"], s["source_ff_id"], obs, v, torch.tensor(0.5)
                )[-1][0]

            torch.testing.assert_close(
                independent_output(x)[:1], independent_output(x[:1])
            )
            bad = dict(np.load(path / "walk-0.npz"))
            bad["block"][:] = 0
            np.savez(path / "bad.npz", **bad)
            with self.assertRaises(ValueError):
                load(path / "bad.npz", "cpu")

    def test_protocol(self):
        for task in (1, 2, 3):
            for cell in controlled(task):
                self.assertEqual(cell.level == "none", cell.topology == "A")
                self.assertEqual(cell.record()["execution"] == "forward", task == 1)
        risk = nnpu(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]), 0.2)
        self.assertTrue(risk.isfinite())
        x = torch.tensor([0.0, 2.0])
        self.assertAlmostEqual(wasserstein(x, x + 1, torch.tensor([0.5, 0.5])), 1)
