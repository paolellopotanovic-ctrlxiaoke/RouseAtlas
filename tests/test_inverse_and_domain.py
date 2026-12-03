import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rouseatlas.audit import compare, score_archive
from rouseatlas.context import observed_backbone, reconstruct_backbone
from rouseatlas.data import demo, load, manifest
from rouseatlas.engine import evaluate, loss
from rouseatlas.matrix import CONTEXTS, cells
from rouseatlas.model import Config, EnsemblePosterior, polymer_descriptors
from rouseatlas.probes import run_probe
from rouseatlas.sweep import choose_width


class InverseAndDomainSuite(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    def test_strict_causal_ar_no_future_or_self_leakage(self):
        # Two flanking domains [0..2] and [7..9] known; middle IDR [3..6] unknown.
        cfg = Config(width=16, core=2, loops=2, sequence="AR", communicate=True)
        model = EnsemblePosterior(cfg).eval()
        n = 10
        known_mask = torch.tensor([True] * 3 + [False] * 4 + [True] * 3)
        base_tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        p_in = torch.where(
            known_mask[:, None],
            torch.nn.functional.one_hot(base_tokens, 20).float(),
            torch.full((n, 20), 1.0 / 20.0),
        )
        obs = (torch.zeros(n, 6), torch.zeros(n, n, 60))
        xt = torch.randn(2, n, 3)

        def ar_logits(toks):
            state = {
                "p_in": p_in,
                "known_mask": known_mask,
                "precision": known_mask.float(),
                "is_masked": (~known_mask).float(),
                "ar_tokens": toks,
            }
            _, aux = model(
                toks, None, obs, xt, xt.new_tensor(0.4), seq_state=state, return_aux=True
            )
            return aux[-1]["seq_logits"]

        ref = ar_logits(base_tokens)
        self.assertTrue(ref.isfinite().all())
        # Perturbing unknown token at index 5 must NOT affect logits at 3, 4, or 5 itself,
        # while changing logits at subsequent unknown index 6.
        mut_future = base_tokens.clone()
        mut_future[5] = 19
        out_future = ar_logits(mut_future)
        torch.testing.assert_close(out_future[3], ref[3], atol=1e-6, rtol=0)
        torch.testing.assert_close(out_future[4], ref[4], atol=1e-6, rtol=0)
        torch.testing.assert_close(out_future[5], ref[5], atol=1e-6, rtol=0)
        self.assertGreater((out_future[6] - ref[6]).abs().max().item(), 1e-4)

        # Perturbing C-terminal known domain token (index 8) IS visible to IDR index 3.
        mut_dom = base_tokens.clone()
        mut_dom[8] = 18
        p_in_dom = torch.where(
            known_mask[:, None],
            torch.nn.functional.one_hot(mut_dom, 20).float(),
            torch.full((n, 20), 1.0 / 20.0),
        )
        state_dom = {
            "p_in": p_in_dom,
            "known_mask": known_mask,
            "precision": known_mask.float(),
            "is_masked": (~known_mask).float(),
            "ar_tokens": mut_dom,
        }
        _, aux_dom = model(
            mut_dom, None, obs, xt, xt.new_tensor(0.4), seq_state=state_dom, return_aux=True
        )
        self.assertGreater((aux_dom[-1]["seq_logits"][3] - ref[3]).abs().max().item(), 1e-4)

        # Fully unknown chain (e.g. Task 2 free IDR or Task 3 endpoints): rank-1 row uses BOS without NaN.
        all_unk = torch.zeros(n, dtype=torch.bool)
        state_zero = {
            "p_in": torch.full((n, 20), 1.0 / 20.0),
            "known_mask": all_unk,
            "precision": torch.zeros(n),
            "is_masked": torch.ones(n),
            "ar_tokens": base_tokens,
        }
        _, aux_zero = model(
            base_tokens, None, obs, xt, xt.new_tensor(0.4), seq_state=state_zero, return_aux=True
        )
        logits_zero = aux_zero[-1]["seq_logits"]
        self.assertTrue(logits_zero.isfinite().all())
        state_zero_mut = {**state_zero, "ar_tokens": (base_tokens + 7) % 20}
        _, aux_zero_mut = model(
            base_tokens, None, obs, xt, xt.new_tensor(0.4), seq_state=state_zero_mut, return_aux=True
        )
        torch.testing.assert_close(aux_zero_mut[-1]["seq_logits"][0], logits_zero[0], atol=1e-6, rtol=0)

    def test_task2_modes_topologies_and_polymer_descriptors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "t2"
            demo(root, task=2)
            s = load(root / "walk-0.npz", "cpu", task=2)
            # Check SCD/SHD analytical differentiability.
            probs = torch.full((8, 20), 1.0 / 20.0, requires_grad=True)
            model_ref = EnsemblePosterior(Config(width=16, core=1, loops=1))
            desc = polymer_descriptors(probs, model_ref.props)
            self.assertEqual(desc.shape, (2,))
            desc.sum().backward()
            self.assertGreater(probs.grad.abs().max().item(), 0.0)

            for seq_mode in ("BFN", "MDLM", "AR"):
                cfg = Config(
                    width=16,
                    core=1,
                    loops=2,
                    communicate=True,
                    sequence=seq_mode,
                    physics=True,
                )
                m = EnsemblePosterior(cfg)
                val = loss(m, s, kobs=4, slots=2, seed=11)
                self.assertTrue(torch.isfinite(val))
                val.backward()
                target_mod = m.ar_decoder if seq_mode == "AR" else m.seq_head
                self.assertTrue(
                    any(p.grad is not None and p.grad.abs().max() > 0 for p in target_mod.parameters())
                )
                m.eval()
                for topo in ("A", "B", "B+", "C"):
                    m_eval = (
                        EnsemblePosterior(
                            Config(
                                width=16,
                                core=1,
                                loops=2,
                                level="none" if topo == "A" else "cov",
                                communicate=(topo == "C"),
                                sequence=seq_mode,
                            )
                        ).eval()
                    )
                    res = evaluate(
                        m_eval,
                        s,
                        kobs=0 if topo == "A" else 4,
                        slots=2,
                        steps=3,
                        seed=19,
                        topology=topo,
                    )
                    self.assertEqual(res["unknown_residues"], len(s["seq_target"]))
                    self.assertTrue(np.isfinite(res["seq_nll"]))
                    self.assertTrue(np.isfinite(res["seq_brier"]))
                    self.assertTrue(0.0 <= res["seq_recovery"] <= 1.0)
                    self.assertEqual(len(res["sampled_sequence"]), len(s["seq_target"]))

    def test_task3_all_contexts_and_four_atom_backbone(self):
        # Verify covalent geometry of reconstruct_backbone and source filtering.
        ca = torch.randn(2, 9, 3)
        bb = reconstruct_backbone(ca, torch.randn(2, 9, 4))
        d_nca = torch.linalg.vector_norm(bb[..., 1, :] - bb[..., 0, :], dim=-1)
        d_cac = torch.linalg.vector_norm(bb[..., 2, :] - bb[..., 1, :], dim=-1)
        d_co = torch.linalg.vector_norm(bb[..., 3, :] - bb[..., 2, :], dim=-1)
        torch.testing.assert_close(d_nca, torch.full_like(d_nca, 1.458), atol=1e-4, rtol=0)
        torch.testing.assert_close(d_cac, torch.full_like(d_cac, 1.529), atol=1e-3, rtol=0)
        torch.testing.assert_close(d_co, torch.full_like(d_co, 1.231), atol=1e-3, rtol=0)
        self.assertEqual(observed_backbone(bb, 0, True, False).count_nonzero(), 0)
        self.assertEqual(observed_backbone(bb, 2, True, True).count_nonzero(), 0)
        self.assertGreater(observed_backbone(bb, 3, True, False).count_nonzero(), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "t3"
            demo(root, task=3)
            s = load(root / "walk-0.npz", "cpu", task=3)
            cfg = Config(
                width=16,
                core=1,
                loops=2,
                communicate=True,
                sequence="BFN",
                backbone=True,
                surface_dim=6,
            )
            model = EnsemblePosterior(cfg)
            for ctx in CONTEXTS:
                model.zero_grad(set_to_none=True)
                obj = loss(model, s, kobs=4, slots=2, seed=31, context_mode=ctx)
                self.assertTrue(torch.isfinite(obj), f"Nonfinite loss on context={ctx}")
                obj.backward()
                self.assertIsNotNone(model.bb_quat.weight.grad)
                res = evaluate(
                    model.eval(),
                    s,
                    kobs=4,
                    slots=2,
                    steps=3,
                    seed=31,
                    context_mode=ctx,
                    topology="C",
                )
                model.train()
                self.assertIn("peptide_bond_mae", res)
                self.assertTrue(np.isfinite(res["peptide_bond_mae"]))
                self.assertTrue(np.isfinite(res["torsion_order_mae"]))
                self.assertTrue(np.isfinite(res["backbone_hbond_mae"]))
                if ctx in {"endpoints", "domain_sequence"}:
                    self.assertEqual(res["observation_ids"], [])

    def test_matrix_instantiation_and_cli_sweep_pipeline(self):
        repo_root = Path(__file__).resolve().parents[1]
        with (repo_root / "experiments/controlled.tsv").open() as f_tsv:
            tsv_rows = list(csv.DictReader(f_tsv, delimiter="\t"))
        self.assertEqual(len(tsv_rows), 180)
        non_mamba = [
            c
            for t in (1, 2, 3)
            for c in cells(t, "controlled")
            if c.mixer != "mamba2"
        ]
        self.assertEqual(len(non_mamba), 153)
        for c in (non_mamba[0], non_mamba[50], non_mamba[-1]):
            w = choose_width(c, target=80000, tolerance=0.5, surface_dim=6)
            self.assertGreaterEqual(w, 16)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Paired Task 2 sweep (BFN vs MDLM) + statistical audit on seq_nll.
            t2_data = tmp_path / "data_t2"
            demo(t2_data, task=2)
            sweep_out = tmp_path / "sweep_t2"
            bfn_id = "287c801750fddadc"
            mdlm_id = "5ccdf5d3d34428e4"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.sweep",
                    "--manifest",
                    str(t2_data / "manifest.csv"),
                    "--out",
                    str(sweep_out),
                    "--cells",
                    bfn_id,
                    mdlm_id,
                    "--seeds",
                    "2026",
                    "--steps",
                    "2",
                    "--grad-accum",
                    "1",
                    "--workers",
                    "0",
                    "--valid-every",
                    "1",
                    "--nfe",
                    "3",
                    "--slots",
                    "2",
                    "--width",
                    "16",
                    "--device",
                    "cpu",
                ],
                check=True,
            )
            audit_res = compare(
                sweep_out / f"{bfn_id}-2026/test.jsonl",
                sweep_out / f"{mdlm_id}-2026/test.jsonl",
                "seq_nll",
                parameter_tolerance=0.2,
            )
            self.assertTrue(np.isfinite(audit_res["paired_delta"]))

            # Task 3 CLI train + eval (--dump-dir) + score_archive + Stage-2 probe on Task 3 checkpoint.
            t3_data = tmp_path / "data_t3"
            demo(t3_data, task=3)
            t3_run = tmp_path / "run_t3"
            # Pick controlled cell with domain_surface + backbone=True.
            surf_bb_cell = next(
                c.record()["id"]
                for c in cells(3, "controlled")
                if c.context == "domain_surface" and c.backbone
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.cli",
                    "train",
                    "--manifest",
                    str(t3_data / "manifest.csv"),
                    "--cell",
                    surf_bb_cell,
                    "--out",
                    str(t3_run),
                    "--steps",
                    "2",
                    "--grad-accum",
                    "1",
                    "--workers",
                    "0",
                    "--valid-every",
                    "1",
                    "--slots",
                    "2",
                    "--width",
                    "16",
                    "--device",
                    "cpu",
                ],
                check=True,
            )
            dump_dir = tmp_path / "dumped"
            eval_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.cli",
                    "eval",
                    "--manifest",
                    str(t3_data / "manifest.csv"),
                    "--checkpoint",
                    str(t3_run / "model.pt"),
                    "--slots",
                    "2",
                    "--nfe",
                    "3",
                    "--device",
                    "cpu",
                    "--dump-dir",
                    str(dump_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            line = json.loads(eval_proc.stdout.strip().splitlines()[0])
            self.assertEqual(line["task"], 3)
            self.assertIn("peptide_bond_mae", line)
            dumped_files = list(dump_dir.glob("*.npz"))
            self.assertEqual(len(dumped_files), 1)
            scored = score_archive(dumped_files[0])
            self.assertGreater(scored["unknown_residues"], 0)
            self.assertAlmostEqual(scored["nll"], line["seq_nll"], places=5)

            # Verify Stage-2 probe works seamlessly on a Task 3 trained model.
            rows = manifest(t3_data / "manifest.csv")
            for r in rows:
                with np.load(r["path"]) as z:
                    d = dict(z)
                np.savez(r["path"], **d, albatross=np.array([1.5, -0.5], dtype=np.float32))
            ckpt = torch.load(t3_run / "model.pt", map_location="cpu", weights_only=True)
            restored_model = EnsemblePosterior(Config(**ckpt["config"]))
            restored_model.load_state_dict(ckpt["model"])
            _, probe_metrics = run_probe(restored_model, rows, "albatross", None, 4, 2, 2, 7)
            self.assertEqual(len(probe_metrics["mae_per_target"]), 2)
            self.assertEqual(len(probe_metrics["family_metrics_per_target"]), 2)

    def test_v45_stage0_backbone_saxs_and_longchain_roster(self):
        from rouseatlas.expand import compute_blocks
        from rouseatlas.saxs import debye, fit_curve

        repo_root = Path(__file__).resolve().parents[1]
        with (repo_root / "experiments/longchain_1912.tsv").open() as f:
            lc_rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(lc_rows), 1912)
        self.assertEqual(len({r["record_id"] for r in lc_rows}), 1912)

        # Verify 1000-frame S01 block splitter guarantees >=64 obs frames and guard separation.
        fake_xyz = np.cumsum(np.random.default_rng(3).normal(size=(1000, 24, 3)), axis=1).astype("f4")
        layouts, tau, ess = compute_blocks(fake_xyz)
        self.assertEqual(len(layouts), 2)
        self.assertEqual(len(layouts[0][0]), 64)
        self.assertGreater(tau, 0.0)
        self.assertGreater(ess, 0.0)

        # Verify Debye SAXS forward and weighted fit.
        q = np.linspace(0.01, 0.25, 20)
        curve = debye(fake_xyz[:8], q)
        fitted = fit_curve(curve, 2.5 * curve + 0.1, np.full_like(q, 0.05))
        self.assertAlmostEqual(fitted["scale"], 2.5, places=4)
        self.assertLess(fitted["reduced_chi2"], 1e-8)

        # Verify source_ff_id=4 (AlphaFlex) keeps bb_obs zero while enabling Stage-0 output supervision.
        with tempfile.TemporaryDirectory() as tmp:
            t3_dir = Path(tmp) / "af_stage0"
            demo(t3_dir, task=3)
            p = t3_dir / "walk-0.npz"
            with np.load(p) as z:
                raw = dict(z)
            raw["source_ff_id"] = np.array(4)
            raw["has_real_bb"] = np.array(False)
            np.savez(p, **raw)
            s = load(p, "cpu", task=3)
            self.assertFalse(bool(s["has_valid_bb"]))
            self.assertIn("bb_stage0", s)
            m = EnsemblePosterior(Config(width=16, core=1, loops=1, sequence="BFN", backbone=True, surface_dim=6))
            # Strict mode: no gradient to bb_quat on source_ff_id=4.
            m.zero_grad(set_to_none=True)
            loss(m, s, kobs=4, slots=2, seed=5, context_mode="domain_surface", backbone_stage0=False).backward()
            self.assertIsNone(m.bb_quat.weight.grad)
            # Stage-0 mode: output-only supervision trains bb_quat while input bb_obs stays zero!
            m.zero_grad(set_to_none=True)
            loss(m, s, kobs=4, slots=2, seed=5, context_mode="domain_surface", backbone_stage0=True).backward()
            self.assertIsNotNone(m.bb_quat.weight.grad)
            self.assertGreater(m.bb_quat.weight.grad.abs().max().item(), 0.0)
            self.assertEqual(m.bb_obs_node.weight.grad.abs().max().item(), 0.0)

    def test_unified_manifest_and_omni_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel_root = Path(tmp) / "ROUSEATLAS_V45"
            s01_dir = rel_root / "s01_task1_task2"
            af_dir = rel_root / "task3_alphaflex"
            at_dir = rel_root / "task3_atlas_replicate_roles"
            demo(s01_dir, task=1)
            demo(af_dir, task=3)
            demo(at_dir, task=3)
            # Namespace homology groups per sub-source while preserving splits, then copy manifests.
            for prefix, sub, mname in (
                ("s01", s01_dir, "manifest_all.csv"),
                ("af", af_dir, "manifest_all.csv"),
                ("at", at_dir, "manifest_k1.csv"),
            ):
                with (sub / "manifest.csv").open() as f_in:
                    rows = list(csv.DictReader(f_in))
                for r in rows:
                    r["group"] = f"{prefix}_{r['group']}"
                for dst in (sub / "manifest.csv", sub / mname):
                    with dst.open("w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=["path", "group", "split"])
                        w.writeheader()
                        w.writerows(rows)

            subprocess.run(
                [sys.executable, "-m", "rouseatlas.expand", "unified", "--release-root", str(rel_root)],
                check=True,
            )
            uni_csv = rel_root / "manifest_unified.csv"
            self.assertTrue(uni_csv.exists())
            with uni_csv.open() as f_uni:
                uni_rows = list(csv.DictReader(f_uni))
            self.assertEqual(len(uni_rows), 12)
            self.assertIn("sample_weight", uni_rows[0])

            out_run = Path(tmp) / "omni_run"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.cli",
                    "train",
                    "--manifest",
                    str(uni_csv),
                    "--omni",
                    "--backbone-stage0",
                    "--out",
                    str(out_run),
                    "--steps",
                    "2",
                    "--grad-accum",
                    "2",
                    "--workers",
                    "0",
                    "--valid-every",
                    "1",
                    "--slots",
                    "2",
                    "--width",
                    "16",
                    "--device",
                    "cpu",
                ],
                check=True,
            )
            # Evaluate the single Omni checkpoint on Task 1 (S01), Task 2 (S01 inverse), and Task 3 (ATLAS 4-atom)!
            for eval_task, eval_manifest in (
                ("1", s01_dir / "manifest.csv"),
                ("2", s01_dir / "manifest.csv"),
                ("3", at_dir / "manifest.csv"),
            ):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "rouseatlas.cli",
                        "eval",
                        "--manifest",
                        str(eval_manifest),
                        "--checkpoint",
                        str(out_run / "model.pt"),
                        "--task",
                        eval_task,
                        "--slots",
                        "2",
                        "--nfe",
                        "3",
                        "--device",
                        "cpu",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                row = json.loads(proc.stdout.strip().splitlines()[0])
                self.assertEqual(row["task"], int(eval_task))
                if eval_task != "1":
                    self.assertIn("seq_nll", row)
                if eval_task == "3":
                    self.assertIn("peptide_bond_mae", row)

    def test_zero_waste_40pct_partition_and_frequency_balancing(self):
        from collections import Counter
        from rouseatlas.partition import (
            classify_polymer_phase,
            compute_sample_weights,
            partition_records,
        )

        self.assertEqual(classify_polymer_phase("GSGSGSFYWGFYWG"), "R1_sticker_prion")
        self.assertEqual(classify_polymer_phase("KKKKKRRRRRGSGS"), "R45_polyelectrolyte")
        self.assertEqual(classify_polymer_phase("EEEEDDDDKKKKRRRR"), "R3_polyampholyte")

        # 42 synthetic constructs: 1 wet-lab homolog, 1 pinned replicate pair, 40 diverse chains.
        recs = []
        for idx in range(42):
            seq = ("KRDE" if idx % 3 == 0 else "GSQP") * (10 + (idx % 4) * 15)
            recs.append(
                {
                    "record_id": f"rec_{idx}",
                    "sequence": seq,
                    "sequence_sha256": f"sha_{idx}",
                    "parent_accession": f"par_{idx // 2 if idx < 6 else idx}",
                    "modality": "allatom" if idx >= 38 else ("domain" if idx >= 30 else "cg"),
                    "topology": "two_domain_linker" if idx % 5 == 0 else "free_idr",
                }
            )
        edges = [
            # 45% edge merges sha_10 and sha_11 into the same cluster.
            ("sha_10", "sha_11", 45.0, 40, 0.9, 0.9, 1e-6),
            # 34% edge (<40%, >=30%) does NOT merge clusters, but flags lt30_to_train=False if split across train/test!
            ("sha_2", "sha_10", 34.0, 35, 0.85, 0.85, 1e-4),
            # Wet-lab hit at 32% reserves only sha_41's cluster.
            ("sha_41", "wet_ped_1", 32.0, 35, 0.9, 0.9, 1e-5),
            # Weak compositional coincidence (evalue=0.4 > 1e-3) at 42% is ignored!
            ("sha_12", "sha_13", 42.0, 25, 0.85, 0.85, 0.4),
        ]
        out = partition_records(
            recs,
            edges_iter=edges,
            wetlab_seq_hashes={"wet_ped_1"},
            pinned_test_ids={"rec_2"},
            identity_cutoff=40.0,
            max_evalue=1e-3,
        )
        by_id = {r["record_id"]: r for r in out}
        # Wet-lab reserves ONLY rec_41; all other 41 records go to train/valid/test (ZERO waste!).
        self.assertEqual(by_id["rec_41"]["split"], "wetlab_reserved")
        active = [r for r in out if r["split"] != "wetlab_reserved"]
        self.assertEqual(len(active), 41)
        # Pinned replicate rec_2 and its parent sibling rec_3 are both in test.
        self.assertEqual(by_id["rec_2"]["split"], "test")
        self.assertEqual(by_id["rec_3"]["split"], "test")
        # 45% homologs rec_10 and rec_11 share the exact same group and split.
        self.assertEqual(by_id["rec_10"]["group"], by_id["rec_11"]["group"])
        self.assertEqual(by_id["rec_10"]["split"], by_id["rec_11"]["split"])
        if by_id["rec_10"]["split"] == "train":
            self.assertFalse(by_id["rec_2"]["lt30_to_train"])

        # Verify compute_sample_weights locks exact 50% : 30% : 20% modality shares despite row imbalance.
        train_rows = [r for r in active if r["split"] == "train"]
        for r in train_rows:
            r["length"] = len(r["sequence"])
            r["polymer_phase"] = classify_polymer_phase(r["sequence"])
        weights = compute_sample_weights(train_rows)
        mod_mass = Counter()
        tot = sum(weights)
        for r, w in zip(train_rows, weights):
            mod_mass[r["modality"]] += w / tot
        self.assertAlmostEqual(mod_mass["cg"], 0.50, places=3)
        self.assertAlmostEqual(mod_mass["domain"], 0.30, places=3)
        self.assertAlmostEqual(mod_mass["allatom"], 0.20, places=3)
