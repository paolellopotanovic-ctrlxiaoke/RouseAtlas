import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rouseatlas.data import demo, load, manifest
from rouseatlas.engine import observe, predict
from rouseatlas.geometry import center
from rouseatlas.metrics import rank_metrics, structural_metrics
from rouseatlas.model import Config, EnsemblePosterior, physical_field
from rouseatlas.probes import run_probe
from rouseatlas.training import lr_multiplier


class PosteriorUpgrade(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        self.model = EnsemblePosterior(
            Config(width=16, core=1, loops=2, communicate=True)
        )

    def test_endpoints_and_bounded_gate(self):
        n = 19
        x = torch.randn(2, n, 3)
        node, pair = torch.zeros(n, 6), torch.zeros(n, n, 60)
        seq = torch.arange(n) % 20
        for t, expected in [(0.0, torch.zeros_like(x)), (1.0, center(x))]:
            result = self.model(seq, None, (node, pair), x, x.new_tensor(t))
            for xyz, _ in result:
                torch.testing.assert_close(xyz, expected)
        self.assertEqual(self.model.anchor_gate(node, pair).count_nonzero(), 0)
        pair[..., 59] = 1
        node[:, 5] = 1 / 64
        gate = self.model.anchor_gate(node, pair)
        self.assertTrue(((gate > 0) & (gate <= 0.5)).all())
        gate.sum().backward()
        self.assertIsNotNone(self.model.prior_precision.grad)

    def test_nonlocal_pair_and_physics(self):
        n = 45
        xyz = torch.randn(1, n, 3)
        z = torch.randn(n, n, 16, requires_grad=True)
        update = self.model.displacements(xyz, torch.randn(1, n, 16), z)
        update[:, 0].sum().backward()
        self.assertGreater(z.grad[0, -1].norm().item(), 0.0)
        probs = torch.eye(20)[[0, 1, 1]]
        f = physical_field(probs, self.model.props)
        self.assertAlmostEqual(float(f[0, 1, 1] / f[0, 2, 1]), 2**0.5, places=5)
        torch.testing.assert_close(f[0, 1, 2], self.model.props[:2, 2].sum())

    def test_geometry_metrics(self):
        x = torch.randn(4, 16, 3)
        w = torch.ones(4) / 4
        report = structural_metrics(x, x, w)
        self.assertAlmostEqual(report["block_distance_covariance_r"], 1.0, places=5)
        line = torch.zeros(2, 8, 3)
        line[:, :, 0] = torch.arange(8) * 3.8
        diag = structural_metrics(line, line, w[:2])
        self.assertEqual(diag["bond_violation_rate"], 0.0)
        self.assertEqual(diag["nonbonded_ca_clash_rate"], 0.0)
        self.assertIsNone(diag["block_distance_covariance_r"])
        # |i-j| == 2 bend (<3.6 A) must not count as nonbonded clash; |i-j| >= 3 must.
        bent = line.clone()
        bent[:, 2, 0] = 3.0
        self.assertEqual(structural_metrics(bent, bent, w[:2])["nonbonded_ca_clash_rate"], 0.0)
        clashed = line.clone()
        clashed[:, 3, 0] = 2.0
        self.assertGreater(
            structural_metrics(clashed, clashed, w[:2])["nonbonded_ca_clash_rate"], 0.0
        )

    def test_pu_ties_and_schedule(self):
        auc, ap = rank_metrics(
            torch.tensor([1.0, 1.0, 0.0, -1.0]), torch.tensor([1, 0, 1, -1])
        )
        self.assertAlmostEqual(auc, 0.25)
        self.assertAlmostEqual(ap, 0.5 * 0.5 + 0.5 * (2 / 3), places=5)
        rates = [lr_multiplier(i, 10, 3) for i in range(1, 11)]
        self.assertEqual(max(rates), 1.0)
        self.assertLess(rates[-1], rates[0])

    def test_real_sequence_only_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i, split in enumerate(("train", "valid", "test")):
                path = Path(tmp) / f"{i}.npz"
                np.savez(
                    path, seq_target=np.arange(10), joint_protected_v1=np.arange(10) % 2
                )
                rows.append({"path": path, "split": split})
            _, r = run_probe(self.model, rows, "joint_protected_v1", 0.2, 64, 2, 1, 10)
            self.assertEqual(r["observation_frames"], 0)
            self.assertIsNotNone(r["positive_vs_unlabeled_auroc"])

    def test_domain_entry_and_rigidity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixtures"
            demo(root)
            p = manifest(root / "manifest.csv")[0]["path"]
            with np.load(p) as src:
                raw = dict(src)
            region = raw["region_id"].copy()
            region[:5] = 1
            region[-5:] = 2
            raw.update(
                region_id=region,
                domain_ref_ca=raw["ca"][0].copy(),
                pose_clamped=np.array(False),
            )
            np.savez(p, **raw)
            s = load(p, "cpu")
            xt = torch.randn(2, len(region), 3)
            pred = predict(
                self.model, s, observe(s, torch.arange(2), "cov"), xt, torch.tensor(0.5)
            )[-1][0]
            mask = region == 2
            actual = torch.cdist(pred[:, mask], pred[:, mask])
            ref = s["template"][mask]
            torch.testing.assert_close(
                actual, torch.cdist(ref, ref).expand_as(actual), atol=2e-5, rtol=1e-5
            )
            pred.square().mean().backward()
            self.assertTrue(self.model.rigid.pose.weight.grad.isfinite().all())

    def precision_case(self, device):
        self.model.to(device)
        x = torch.randn(3, 12, 3, device=device)
        node = x.new_zeros(12, 6)
        pair = x.new_zeros(12, 12, 60)
        seq = torch.arange(12, device=device)

        def run():
            return self.model(seq, None, (node, pair), x, x.new_tensor(0.53))[-1][0]

        ref = run()
        with torch.autocast(device, dtype=torch.bfloat16):
            fast = run()
        self.assertEqual(fast.dtype, torch.float32)
        torch.testing.assert_close(fast, ref, rtol=0.03, atol=0.03)

    def test_unbounded_displacement_and_af_calvados_surface(self):
        with torch.no_grad():
            self.model.disp_scale.fill_(20.0)
            self.model.pair_edge.bias.fill_(2.0)
        n = 16
        x = torch.zeros(2, n, 3)
        x[:, :, 0] = torch.arange(n) * 3.8
        node, pair = torch.zeros(n, 6), torch.zeros(n, n, 60)
        seq = torch.arange(n) % 20
        pred = self.model(seq, None, (node, pair), x, x.new_tensor(0.5))[-1][0]
        base = center(x) * math.sin(math.pi / 4)
        self.assertGreater((pred - base).norm(dim=-1).max().item(), 5.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixtures"
            demo(root)
            p = manifest(root / "manifest.csv")[0]["path"]
            with np.load(p) as src:
                raw = dict(src)
            region = raw["region_id"].copy()
            region[:5] = 1
            surf = np.ones((len(region), 4), dtype=np.float32) * 2.5
            raw.update(
                source_ff_id=np.array(0),
                region_id=region,
                domain_ref_ca=raw["ca"][0].copy(),
                pose_clamped=np.array(False),
                dom_surf_feat=surf,
                has_surf_mask=np.ones(len(region), dtype=bool),
            )
            np.savez(p, **raw)
            s = load(p, "cpu")
            self.assertTrue(s["has_surf_mask"][:5].all())
            self.assertFalse(s["has_surf_mask"][5:].any())
            self.assertEqual(s["dom_surf_feat"][5:].abs().max().item(), 0.0)

    def test_cpu_bf16(self):
        self.precision_case("cpu")

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "requires CUDA BF16",
    )
    def test_h20_bf16(self):
        self.precision_case("cuda")
