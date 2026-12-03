import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rouseatlas.audit import compare, score_archive
from rouseatlas.data import demo, manifest
from rouseatlas.model import Config, EnsemblePosterior
from rouseatlas.probes import run_probe


class Workflow(unittest.TestCase):
    def test_retrospective(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.npz"
            target = np.arange(4)
            np.savez(
                path,
                seq_target=target,
                seq_known_mask=np.array([1, 0, 0, 1], bool),
                sequence_posterior=np.eye(20)[target],
            )
            metrics = score_archive(path)
            self.assertEqual(metrics["unknown_residues"], 2)
            self.assertEqual(metrics["brier"], 0)

    def test_budget_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            row = {
                "cell_id": "x",
                "group": "g",
                "parameter_count": 100,
                "task": 1,
                "seed": 0,
                "nfe": 4,
                "slots": 2,
                "train_tokens": 100,
                "split_hash": "s",
                "frame_manifest_hash": "f",
                "ree_w1": 2.0,
            }
            a.write_text(json.dumps(row))
            b.write_text(json.dumps(dict(row, cell_id="y", ree_w1=3.0)))
            self.assertEqual(compare(a, b, "ree_w1")["paired_delta"], 1.0)
            b.write_text(json.dumps(dict(row, nfe=8)))
            with self.assertRaises(ValueError):
                compare(a, b, "ree_w1")

    def test_frozen_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo"
            demo(root)
            rows = manifest(root / "manifest.csv")
            for r in rows:
                with np.load(r["path"]) as f:
                    data = dict(f)
                labels = np.arange(len(data["seq_target"])) % 2
                np.savez(
                    r["path"],
                    **data,
                    albatross=np.array([2.0, 4.0]),
                    joint_protected_v1=labels,
                )
            model = EnsemblePosterior(Config(width=16, core=1, loops=1))
            for task in ("albatross", "joint_protected_v1"):
                head, metrics = run_probe(model, rows, task, 0.2, 1, 2, 1, 42)
                self.assertTrue(metrics)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                self.assertTrue(torch.isfinite(head.weight).all())
