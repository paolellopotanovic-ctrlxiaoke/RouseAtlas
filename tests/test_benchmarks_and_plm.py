import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rouseatlas.benchmarks import parse_pdb_ensemble
from rouseatlas.context import IDEAL_BACKBONE
from rouseatlas.data import demo, load, manifest
from rouseatlas.engine import loss
from rouseatlas.matrix import cells
from rouseatlas.model import ALPHABET, Config, EnsemblePosterior
from rouseatlas.plm import extract_manifest_embeddings, load_plm_features, plm_key


def write_mock_pdb(path, ca_frames):
    """Write a multi-MODEL 4-atom (N, CA, C, O) PDB from C-alpha frames [F, L, 3]."""
    local = np.asarray(IDEAL_BACKBONE, dtype=np.float32)
    lines = []
    atom_id = 1
    for m_idx, frame in enumerate(ca_frames, 1):
        lines.append(f"MODEL     {m_idx:4d}")
        for r_idx, ca_xyz in enumerate(frame, 1):
            for aname, offset in zip((" N  ", " CA ", " C  ", " O  "), local):
                x, y, z = ca_xyz + offset
                lines.append(
                    f"ATOM  {atom_id:5d} {aname} ALA A{r_idx:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                )
                atom_id += 1
        lines.append("ENDMDL")
    Path(path).write_text("\n".join(lines) + "\n")


class BenchmarksAndPLMTests(unittest.TestCase):
    def test_atlas_40pct_guard_s08_kmax_and_lt30_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel_root = Path(tmp) / "ROUSEATLAS_V45"
            at_dir = rel_root / "task3_atlas_replicate_roles"
            s08_dir = rel_root / "allatom_bioemu_s08"
            demo(at_dir, task=3)
            demo(s08_dir, task=1)

            # Write manifest_40pct_k8.csv with lt30_to_train tags.
            with (at_dir / "manifest.csv").open() as f:
                rows = list(csv.DictReader(f))
            for idx, r in enumerate(rows):
                r["lt30_to_train"] = "True" if r["split"] == "test" else ""
            k8_csv = at_dir / "manifest_40pct_k8.csv"
            with k8_csv.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["path", "group", "split", "lt30_to_train"])
                w.writeheader()
                w.writerows(rows)

            t3_cell = next(
                c.record()["id"]
                for c in cells(3, "controlled")
                if c.context == "domain_surface" and c.backbone
            )
            out_at = Path(tmp) / "run_atlas40"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.cli",
                    "train",
                    "--manifest",
                    str(k8_csv),
                    "--cell",
                    t3_cell,
                    "--kobs",
                    "8",
                    "--fixed-steps",
                    "--out",
                    str(out_at),
                    "--steps",
                    "1",
                    "--grad-accum",
                    "1",
                    "--workers",
                    "0",
                    "--slots",
                    "2",
                    "--width",
                    "16",
                    "--device",
                    "cpu",
                ],
                check=True,
            )
            ev_lt30 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.cli",
                    "eval",
                    "--manifest",
                    str(k8_csv),
                    "--checkpoint",
                    str(out_at / "model.pt"),
                    "--lt30-only",
                    "--slots",
                    "2",
                    "--nfe",
                    "2",
                    "--device",
                    "cpu",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(ev_lt30.stdout.strip().splitlines()[0])
            self.assertTrue(parsed["lt30_only"])

            # Shrink role==0 frames in S08 sample to 3 (< kobs=8) and verify adaptive clamp.
            s08_npz = s08_dir / "walk-0.npz"
            with np.load(s08_npz) as d:
                raw = dict(d)
            # 3 obs, 3 slot, 3 held = 9 frames total
            for k in ("ca", "ca_mask", "weights", "role", "block", "frame_id", "bb_ncaco"):
                if k in raw:
                    raw[k] = raw[k][:9]
            raw["role"] = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
            raw["block"] = raw["role"].copy()
            raw["frame_id"] = np.arange(9, dtype=np.int64)
            np.savez(s08_npz, **raw)
            loaded_s08 = load(s08_npz, "cpu", task=1)
            self.assertTrue(bool(loaded_s08["variable_kobs"]))
            m = EnsemblePosterior(Config(width=16, core=1, loops=1))
            val = loss(m, loaded_s08, kobs=8, slots=2, seed=11)
            self.assertTrue(torch.isfinite(val))

    def test_leak_free_plm_zero_init_adapter_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            t3_dir = Path(tmp) / "t3_plm"
            cache_dir = Path(tmp) / "plm_cache"
            demo(t3_dir, task=3)
            meta = extract_manifest_embeddings(
                [t3_dir / "manifest.csv"], cache_dir, model_name="mock_32", device="cpu"
            )
            self.assertEqual(meta["dim"], 32)

            # Anti-leakage proof: mutating unknown IDR residues must NOT change domain pLM key or features!
            s = load(t3_dir / "walk-0.npz", "cpu", task=3)
            known = s["region_id"] > 0
            mutated_seq = s["seq_target"].clone()
            mutated_seq[~known] = (mutated_seq[~known] + 7) % 20
            self.assertEqual(plm_key(s["seq_target"], known), plm_key(mutated_seq, known))
            f_orig = load_plm_features(cache_dir, s["seq_target"], known, "cpu", 32)
            f_mut = load_plm_features(cache_dir, mutated_seq, known, "cpu", 32)
            torch.testing.assert_close(f_orig, f_mut)
            self.assertEqual(f_orig[~known].abs().max().item(), 0.0)
            self.assertIsNone(load_plm_features(cache_dir, s["seq_target"], torch.zeros_like(known), "cpu", 32))

            # Zero-init equivalence at initialization + non-zero gradient flow into plm_proj!
            torch.manual_seed(99)
            m_base = EnsemblePosterior(Config(width=16, core=1, loops=1, sequence="BFN"))
            torch.manual_seed(99)
            m_plm = EnsemblePosterior(Config(width=16, core=1, loops=1, sequence="BFN", plm_dim=32))
            # Copy trunk weights and fix global torch RNG so t and xt match identically.
            m_plm.load_state_dict(m_base.state_dict(), strict=False)
            torch.manual_seed(21)
            l_base = loss(m_base, s, kobs=2, slots=2, seed=21, context_mode="domain_ca")
            torch.manual_seed(21)
            l_plm = loss(m_plm, s, kobs=2, slots=2, seed=21, context_mode="domain_ca", plm_cache=cache_dir)
            torch.testing.assert_close(l_base, l_plm)
            l_plm.backward()
            self.assertIsNotNone(m_plm.plm_proj.weight.grad)
            self.assertGreater(m_plm.plm_proj.weight.grad.abs().max().item(), 0.0)

            # End-to-end CLI train + eval with --plm-cache
            run_dir = Path(tmp) / "plm_run"
            t3_cell = next(c.record()["id"] for c in cells(3, "controlled") if c.context == "domain_ca" and not c.backbone)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.cli",
                    "train",
                    "--manifest",
                    str(t3_dir / "manifest.csv"),
                    "--cell",
                    t3_cell,
                    "--plm-cache",
                    str(cache_dir),
                    "--out",
                    str(run_dir),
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
            ev = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.cli",
                    "eval",
                    "--manifest",
                    str(t3_dir / "manifest.csv"),
                    "--checkpoint",
                    str(run_dir / "model.pt"),
                    "--plm-cache",
                    str(cache_dir),
                    "--slots",
                    "2",
                    "--nfe",
                    "2",
                    "--device",
                    "cpu",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("rg_w1", json.loads(ev.stdout.strip().splitlines()[0]))

    def test_external_benchmarks_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            t2_dir = tmp_p / "t2"
            demo(t2_dir, task=2)
            rows = manifest(t2_dir / "manifest.csv")
            cache_dir = tmp_p / "plm_cache"
            for r in rows:
                with np.load(r["path"]) as d:
                    raw = dict(d)
                raw["source_ff_id"] = np.array(2)
                np.savez(
                    r["path"],
                    **raw,
                    albatross=np.array([1.2, 3.4], dtype=np.float32),
                    joint_protected_v1=np.arange(len(raw["seq_target"])) % 2,
                )
            extract_manifest_embeddings([t2_dir / "manifest.csv"], cache_dir, model_name="mock_16", device="cpu")

            # 1. Polymer & composition_prior baseline + oracle-md refolding
            pol_jsonl = tmp_p / "pol_t2.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.benchmarks",
                    "polymer",
                    "--manifest",
                    str(t2_dir / "manifest.csv"),
                    "--method",
                    "composition_prior",
                    "--task",
                    "2",
                    "--kobs",
                    "4",
                    "--slots",
                    "3",
                    "--out",
                    str(pol_jsonl),
                ],
                check=True,
            )
            self.assertTrue(pol_jsonl.is_file())

            orc_out = tmp_p / "oracle.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.benchmarks",
                    "oracle-md",
                    "--manifest",
                    str(t2_dir / "manifest.csv"),
                    "--designs",
                    str(pol_jsonl),
                    "--simulator",
                    "flory_saw",
                    "--task",
                    "2",
                    "--frames",
                    "6",
                    "--slots",
                    "3",
                    "--out",
                    str(orc_out),
                ],
                check=True,
            )
            orc_data = json.loads(orc_out.read_text())
            self.assertIn("oracle_rg_w1", orc_data["summary"]["metrics"])

            # 2. Multi-MODEL 4-atom PDB external ensemble scoring (IDPFold2 / cg2all adapter)
            pred_dir = tmp_p / "ext_preds"
            pred_dir.mkdir()
            test_row = next(r for r in rows if r["split"] == "test")
            with np.load(test_row["path"]) as d:
                ca_true = d["ca"][:4]
                seq_str = "".join(ALPHABET[int(i)] for i in d["seq_target"])
            pdb_file = pred_dir / f"{test_row['path'].stem}.pdb"
            write_mock_pdb(pdb_file, ca_true)
            ca_parsed, bb_parsed = parse_pdb_ensemble(pdb_file)
            self.assertEqual(ca_parsed.shape, ca_true.shape)
            self.assertIsNotNone(bb_parsed)

            ext_jsonl = tmp_p / "ext.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.benchmarks",
                    "external-ensemble",
                    "--manifest",
                    str(t2_dir / "manifest.csv"),
                    "--pred-dir",
                    str(pred_dir),
                    "--method-name",
                    "IDPFold2_mock",
                    "--task",
                    "1",
                    "--slots",
                    "4",
                    "--out",
                    str(ext_jsonl),
                ],
                check=True,
            )
            ext_rec = json.loads(ext_jsonl.read_text().splitlines()[0])
            self.assertIn("peptide_bond_mae", ext_rec)

            # 3. Replicate noise-floor & Wet-lab (PED + SAXS) benchmark
            rel_root = tmp_p / "ROUSEATLAS_V45"
            rep_dir = rel_root / "replicates_100"
            wet_dir = rel_root / "wetlab_priority"
            (wet_dir / "ped").mkdir(parents=True)
            (wet_dir / "saxs").mkdir(parents=True)
            rep_dir.mkdir(parents=True)
            np.savez(rep_dir / "rep0.npz", ca_A=ca_true)
            (rep_dir / "replicate_manifest.jsonl").write_text(
                json.dumps({"record_id": test_row["path"].stem, "sequence": seq_str, "trajectory": "rep0.npz"}) + "\n"
            )
            (rep_dir / "replicate_noise_baseline.json").write_text(
                json.dumps({"by_length": {"all": {"metrics": {"rg_w1_A": {"mean": 0.25}}}}})
            )
            rep_out = tmp_p / "rep_floor.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.benchmarks",
                    "replicate-floor",
                    "--release-root",
                    str(rel_root),
                    "--pred-dir",
                    str(pred_dir),
                    "--out",
                    str(rep_out),
                ],
                check=True,
            )
            self.assertEqual(json.loads(rep_out.read_text())["evaluated_proteins"], 1)

            # Wet-lab PED + SAXS fixture
            np.savez(
                wet_dir / "ped/PED_TEST.npz",
                ca=ca_true,
                bb_ncaco=bb_parsed,
                weights=np.ones(len(ca_true), dtype=np.float64),
                sequence=np.array(seq_str),
                source_ff_id=np.array(3),
                has_real_bb=np.array(True),
                backmapped=np.array(False),
            )
            (wet_dir / "ped_manifest.jsonl").write_text(
                json.dumps(
                    {
                        "ensemble_id": "PED_TEST",
                        "sequence": seq_str,
                        "path": "ped/PED_TEST.npz",
                        "protein_group": "Sic1",
                        "modifications": [],
                        "scoring_geometries": ["ca", "bb_ncaco"],
                    }
                )
                + "\n"
            )
            write_mock_pdb(pred_dir / "PED_TEST.pdb", ca_true)
            q = np.linspace(0.02, 0.2, 16)
            from rouseatlas.saxs import debye

            iq = debye(ca_true, q)
            np.savetxt(wet_dir / "saxs/SAS_TEST.dat", np.column_stack((q, 2.0 * iq + 0.05, np.full_like(q, 0.02))))
            (wet_dir / "saxs_scoring_manifest.jsonl").write_text(
                json.dumps(
                    {
                        "accession": "SAS_TEST",
                        "curve": "saxs/SAS_TEST.dat",
                        "eligible_for_s01_xray_scoring": True,
                        "structural_domain_class": "pure_IDR",
                    }
                )
                + "\n"
            )
            (wet_dir / "saxs_annotations.jsonl").write_text(
                json.dumps({"accession": "SAS_TEST", "sequence": seq_str}) + "\n"
            )
            write_mock_pdb(pred_dir / "SAS_TEST.pdb", ca_true)
            wet_out = tmp_p / "wet.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rouseatlas.benchmarks",
                    "wetlab",
                    "--release-root",
                    str(rel_root),
                    "--pred-dir",
                    str(pred_dir),
                    "--out",
                    str(wet_out),
                ],
                check=True,
            )
            wet_res = json.loads(wet_out.read_text())
            self.assertIn("unmodified", wet_res["ped_summary"]["ca"])
            self.assertIn("pure_IDR", wet_res["saxs_summary"])

            # 4. Task 4 probe baselines (biophysics & frozen pLM)
            for bmode in ("biophysics", "plm"):
                p_out = tmp_p / f"probe_{bmode}.json"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "rouseatlas.benchmarks",
                        "probe-baseline",
                        "--manifest",
                        str(t2_dir / "manifest.csv"),
                        "--task",
                        "albatross",
                        "--baseline",
                        bmode,
                        "--plm-cache",
                        str(cache_dir),
                        "--epochs",
                        "3",
                        "--out",
                        str(p_out),
                    ],
                    check=True,
                )
                self.assertEqual(len(json.loads(p_out.read_text())["mae_per_target"]), 2)


            # Verify long-chain (>=320 residues) block checkpointing runs cleanly in 24GB-safe mode.
            n_long = 330
            m_long = EnsemblePosterior(Config(width=16, core=1, loops=2))
            seq_l = torch.arange(n_long) % 20
            obs_l = (torch.zeros(n_long, 6), torch.zeros(n_long, n_long, 60))
            xt_l = torch.randn(2, n_long, 3)
            out_l = m_long(seq_l, None, obs_l, xt_l, torch.tensor(0.5))[-1][0]
            out_l.square().mean().backward()
            self.assertIsNotNone(m_long.blocks[0].qkv.weight.grad if hasattr(m_long.blocks[0], "qkv") else m_long.blocks[0].contour.qkv.weight.grad)

            # Verify multi-device sweep worker pool + --resume idempotence.
            sw_out = Path(tmp) / "multi_sweep"
            t1_cells = [c.record()["id"] for c in list(cells(1, "controlled"))[:2]]
            t1_dir = Path(tmp) / "t1_sw"
            demo(t1_dir, task=1)
            for _ in range(2):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "rouseatlas.sweep",
                        "--manifest",
                        str(t1_dir / "manifest.csv"),
                        "--cells",
                        *t1_cells,
                        "--seeds",
                        "2026",
                        "--devices",
                        "cpu",
                        "cpu",
                        "--resume",
                        "--steps",
                        "1",
                        "--grad-accum",
                        "1",
                        "--workers",
                        "0",
                        "--valid-every",
                        "1",
                        "--nfe",
                        "2",
                        "--slots",
                        "2",
                        "--width",
                        "16",
                        "--out",
                        str(sw_out),
                    ],
                    check=True,
                )
            for cid in t1_cells:
                self.assertTrue((sw_out / f"{cid}-2026/test.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
