"""Unified external baseline, refolding oracle, replicate-floor, and wet-lab benchmarks.

Subcommands:
  polymer            Analytical & empirical baselines (gaussian_chain, flory_saw,
                     obs_bootstrap, composition_prior) on any manifest test split.
  external-ensemble  Score external 3D ensemble generators (STARLING, IDPFold2,
                     IDPForge, BioEmu, or cg2all-backmapped PDB/NPZ directories).
  replicate-floor    Compare predicted ensembles against the 100 independent OpenMM
                     CALVADOS2 trajectories and noise floor in ROUSEATLAS_V45/replicates_100.
  oracle-md          Closed-loop inverse-design refolding referee (OpenMM CALVADOS2
                     or fast Flory SAW) comparing RouseAtlas vs ProteinMPNN / ESM-IF1.
  wetlab             Blind wet-lab evaluation on PED (8 NMR/SAXS/FRET ensembles with
                     protein macro-averaging) and PeptoneDB-SAXS X-ray curves.
  probe-baseline     Task 4 ALBATROSS & DisProt nnPU baselines (biophysics vs frozen pLM).
  summarize          Group-macro-averaged metrics + 2,000x family bootstrap 95% CIs.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
import torch
from torch.nn import functional as F

from .cli import restored, seed_all
from .context import align_target_frames
from .data import block_weights, draw, load, manifest
from .engine import sample, targets, wasserstein
from .geometry import center, rg
from .metrics import backbone_metrics, structural_metrics
from .model import ALPHABET, RESIDUE_PARAMETERS, polymer_descriptors
from .observations import features
from .probes import fit_linear_probe
from .saxs import debye, fit_curve


def baseline_polymer_descriptors(probabilities, props, block_size=256):
    """Exact full-sequence descriptors with bounded pair memory for CPU baselines."""
    charge, stickiness, _ = (probabilities.float() @ props.float()).unbind(-1)
    n = len(charge)
    if n < 2:
        return charge.new_zeros(2)
    # Accumulate in float64 to avoid length-dependent roundoff from blocking.
    total = torch.zeros(2, dtype=torch.float64, device=charge.device)
    columns = torch.arange(n, device=charge.device)
    for start in range(0, n, block_size):
        stop = min(n, start + block_size)
        rows = torch.arange(start, stop, device=charge.device)
        sep = columns[None, :] - rows[:, None]
        mask = sep > 0
        distance = sep.clamp_min(1).float()
        scd = charge[start:stop, None] * charge[None, :] * distance.sqrt()
        shd = (stickiness[start:stop, None] + stickiness[None, :]) / distance
        total = total + torch.stack((scd[mask].double().sum(), shd[mask].double().sum()))
    return (total / n).float()

AA_INDEX = {aa: i for i, aa in enumerate(ALPHABET)}
ATOM_ORDER = {"N": 0, "CA": 1, "C": 2, "O": 3}


def encode_sequence(seq_str, device="cpu"):
    try:
        idx = [AA_INDEX[ch] for ch in seq_str.strip()]
    except KeyError as exc:
        raise ValueError(f"Non-canonical residue in sequence: {exc}") from exc
    return torch.tensor(idx, dtype=torch.int64, device=device)


def parse_pdb_ensemble(pdb_path):
    """Parse multi-MODEL or single-MODEL PDB into ca [F, L, 3] and optional bb [F, L, 4, 3]."""
    models_res = []
    cur_res = {}
    cur_order = []
    for raw_line in Path(pdb_path).read_text(errors="replace").splitlines():
        rec = raw_line[:6].strip()
        if rec == "MODEL":
            cur_res = {}
            cur_order = []
        elif rec == "ENDMDL":
            if cur_order:
                models_res.append((cur_order, cur_res))
            cur_res = {}
            cur_order = []
        elif rec == "ATOM":
            atom_name = raw_line[12:16].strip()
            if atom_name not in ATOM_ORDER:
                continue
            alt = raw_line[16:17].strip()
            if alt not in ("", "A", "1"):
                continue
            chain = raw_line[21:22]
            resseq = raw_line[22:27]
            key = (chain, resseq)
            if key not in cur_res:
                cur_res[key] = {}
                cur_order.append(key)
            xyz = (
                float(raw_line[30:38]),
                float(raw_line[38:46]),
                float(raw_line[46:54]),
            )
            cur_res[key][atom_name] = xyz
    if cur_order:
        models_res.append((cur_order, cur_res))
    if not models_res:
        raise ValueError(f"No backbone atoms found in {pdb_path}")
    n_res = len(models_res[0][0])
    ca = np.zeros((len(models_res), n_res, 3), dtype=np.float32)
    bb = np.zeros((len(models_res), n_res, 4, 3), dtype=np.float32)
    bb_ok = True
    for f_idx, (order, res_map) in enumerate(models_res):
        if len(order) != n_res:
            raise ValueError(f"Inconsistent residue count across MODELS in {pdb_path}")
        for r_idx, key in enumerate(order):
            atoms = res_map[key]
            if "CA" not in atoms:
                raise ValueError(f"Missing CA atom at residue {r_idx} in {pdb_path}")
            ca[f_idx, r_idx] = atoms["CA"]
            for aname, a_idx in ATOM_ORDER.items():
                if aname in atoms:
                    bb[f_idx, r_idx, a_idx] = atoms[aname]
                else:
                    bb_ok = False
    return ca, (bb if bb_ok else None)


def load_external_prediction(pred_dir, row, expected_len=None):
    """Locate <record_id|stem>.{npz,npy,pdb} in pred_dir and return (ca [F,L,3], bb_or_None)."""
    pred_dir = Path(pred_dir)
    stem = Path(row["path"]).stem if isinstance(row, dict) and "path" in row else str(row)
    rec_id = row.get("record_id", "") if isinstance(row, dict) else ""
    candidates = [c for c in (rec_id, stem, Path(str(stem)).name) if c]
    for base in candidates:
        for ext in (".npz", ".npy", ".pdb"):
            p = pred_dir / f"{base}{ext}"
            if not p.is_file():
                continue
            if ext == ".pdb":
                ca, bb = parse_pdb_ensemble(p)
            elif ext == ".npy":
                arr = np.load(p, allow_pickle=False).astype(np.float32)
                ca, bb = arr, None
            else:
                with np.load(p, allow_pickle=False) as d:
                    ca_key = next(
                        (k for k in ("ca_pred", "ca", "ca_A", "coords") if k in d), None
                    )
                    bb_key = next(
                        (k for k in ("bb_pred", "bb_ncaco", "bb") if k in d), None
                    )
                    if ca_key is None and bb_key is not None:
                        bb = d[bb_key].astype(np.float32)
                        ca = bb[:, :, 1, :]
                    elif ca_key is not None:
                        ca = d[ca_key].astype(np.float32)
                        bb = d[bb_key].astype(np.float32) if bb_key is not None else None
                    else:
                        raise ValueError(f"No coordinate array in {p}")
            if ca.ndim == 2 and ca.shape[-1] == 3:
                ca = ca[None]
            if expected_len is not None and ca.shape[1] != expected_len:
                raise ValueError(
                    f"Length mismatch in {p}: got {ca.shape[1]}, expected {expected_len}"
                )
            return ca, bb
    raise FileNotFoundError(
        f"No prediction archive (.npz/.npy/.pdb) found in {pred_dir} for {candidates}"
    )


def generate_polymer_chain(
    seq_tokens,
    slots,
    method,
    rng,
    template=None,
    region_id=None,
    obs_ca=None,
):
    """Analytical & empirical C-alpha ensemble baselines in Angstrom."""
    n = len(seq_tokens)
    device = seq_tokens.device
    if method == "obs_bootstrap":
        if obs_ca is None or len(obs_ca) == 0:
            method = "gaussian_chain"
        else:
            picks = torch.randint(len(obs_ca), (slots,), generator=rng).to(device)
            coords = obs_ca[picks].clone()
            if template is None or region_id is None or not (region_id > 0).any():
                coords = center(coords)
            return coords

    nu = 0.50
    if method == "flory_saw":
        props = torch.tensor(RESIDUE_PARAMETERS, dtype=torch.float32, device=device)
        onehot = F.one_hot(seq_tokens, 20).float()
        scd, shd = polymer_descriptors(onehot, props).tolist()
        # Empirical Flory exponent response to charge patterning & stickiness.
        nu = max(0.42, min(0.66, 0.588 - 0.012 * scd - 0.045 * (shd - 0.45)))

    # Correlated directional step persistence tuned to match target Flory scaling nu.
    persistence = max(0.0, min(0.88, 2.0 * (nu - 0.50) / 0.18))
    raw_steps = torch.randn((slots, max(1, n - 1), 3), generator=rng, dtype=torch.float32).to(device)
    dirs = torch.zeros_like(raw_steps)
    dirs[:, 0] = F.normalize(raw_steps[:, 0], dim=-1)
    for i in range(1, raw_steps.size(1)):
        blended = persistence * dirs[:, i - 1] + math.sqrt(1.0 - persistence**2) * raw_steps[:, i]
        dirs[:, i] = F.normalize(blended, dim=-1)
    coords = torch.zeros((slots, n, 3), dtype=torch.float32, device=device)
    if n > 1:
        coords[:, 1:] = (dirs * 3.8).cumsum(dim=1)
    if template is not None and region_id is not None and (region_id > 0).any():
        # Anchor IDR segments to the canonicalized domain template.
        out = template[None].expand(slots, -1, -1).clone()
        idr = region_id == 0
        # Pin IDR segments to adjacent domain anchor residues when present.
        i = 0
        while i < n:
            if not idr[i]:
                i += 1
                continue
            j = i
            while j < n and idr[j]:
                j += 1
            seg = coords[:, i:j] - coords[:, i : i + 1]
            left_anchor = out[:, i - 1 : i] if i > 0 else None
            right_anchor = out[:, j : j + 1] if j < n else None
            if left_anchor is not None and right_anchor is not None:
                start = left_anchor + F.normalize(seg[:, :1] + 1e-4, dim=-1) * 3.8
                shifted = seg + start
                # Linear bridge correction so right attachment closes cleanly at 3.8 A.
                L_seg = j - i
                alpha = torch.linspace(0.0, 1.0, L_seg + 1, device=device)[1:][None, :, None]
                drift = right_anchor - (shifted[:, -1:] + F.normalize(right_anchor - shifted[:, -1:], dim=-1) * 3.8)
                out[:, i:j] = shifted + alpha * drift
            elif left_anchor is not None:
                step0 = F.normalize(raw_steps[:, min(i, raw_steps.size(1) - 1) : min(i, raw_steps.size(1) - 1) + 1], dim=-1) * 3.8
                out[:, i:j] = left_anchor + step0 + seg
            elif right_anchor is not None:
                step0 = F.normalize(raw_steps[:, 0:1], dim=-1) * 3.8
                out[:, i:j] = right_anchor - step0 - (coords[:, j - 1 : j] - coords[:, i:j])
            else:
                out[:, i:j] = center(seg)
            i = j
        return out
    return center(coords)


def evaluate_ensemble_predictions(pred, bb_pred, s, held, obs_ids):
    """Exact RouseAtlas evaluation dictionary for any predicted ensemble `pred` [K, L, 3]."""
    true = s["ca"][held]
    w, _ = block_weights(s, held)
    mean, var, valid = targets(s, held)
    pair = torch.triu(torch.ones_like(mean, dtype=torch.bool), 1)
    dist = lambda x: torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
    empirical = sum(dist(x) for x in pred) / len(pred)
    contact = sum((dist(x) < 8).float() for x in pred) / len(pred)
    freq = sum(a * (dist(x) < 8).float() for a, x in zip(w, true))
    rare = (freq > 0) & (freq <= 0.1) & pair
    ece = 0.0
    for i in range(10):
        b = rare & ((10 * contact).long().clamp(max=9) == i)
        if b.any():
            ece += float(
                b.sum() / rare.sum() * (contact[b].mean() - freq[b].mean()).abs()
            )
    ree = lambda x: torch.linalg.vector_norm(x[:, 0] - x[:, -1], dim=-1)
    bb_eval = {}
    if bb_pred is not None and "bb_ncaco" in s and bool(s.get("has_valid_bb", False)):
        bb_eval = backbone_metrics(bb_pred, s["bb_ncaco"][held], w)
    emp_var = (
        sum((dist(x) - empirical).square() for x in pred) / max(1, len(pred) - 1)
        if len(pred) > 1
        else torch.zeros_like(empirical)
    )
    return {
        **structural_metrics(pred, true, w),
        **bb_eval,
        "rg_w1": wasserstein(rg(pred), rg(true), w),
        "ree_w1": wasserstein(ree(pred), ree(true), w),
        "macro_mean_distance_mae": float((empirical - mean)[pair].abs().mean()),
        "macro_variance_mae": float((emp_var - var)[pair].abs().mean())
        if valid
        else None,
        "sampled_mean_distance_mae": float((empirical - mean)[pair].abs().mean()),
        "rare_pairs": int(rare.sum()),
        "rare_contact_ece": ece if rare.any() else None,
        "observation_ids": s["frame_id"][obs_ids].tolist() if obs_ids is not None else [],
    }


def summarize_records(records, seed=2026):
    """Macro-average numeric metrics across homology groups with 2,000x group bootstrap."""
    ignore = {
        "task",
        "length",
        "seed",
        "train_tokens",
        "slots",
        "parameter_count",
        "inference_loops",
        "nfe",
        "rare_pairs",
        "unknown_residues",
        "lt30_only",
        "requested_kobs",
        "actual_kobs",
    }
    by_metric_group = defaultdict(lambda: defaultdict(list))
    by_band_metric_group = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in records:
        grp = r.get("group", r.get("file", "g"))
        length = r.get("length")
        band = None
        if isinstance(length, int) and length > 0:
            band = (
                "L_short_<50"
                if length < 50
                else (
                    "L_med_50_99"
                    if length < 100
                    else ("L_long_100_249" if length < 250 else "L_ultra_250p")
                )
            )
        for k, v in r.items():
            if k in ignore or isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if math.isfinite(float(v)):
                by_metric_group[k][grp].append(float(v))
                if band is not None:
                    by_band_metric_group[k][band][grp].append(float(v))
    rng = np.random.default_rng(seed)
    summary = {"samples": len(records), "groups": len({r.get("group", i) for i, r in enumerate(records)}), "metrics": {}}
    for metric, grp_map in sorted(by_metric_group.items()):
        vals = np.array([fmean(v) for v in grp_map.values()], dtype=float)
        ci = None
        if len(vals) > 1:
            draws = vals[rng.integers(len(vals), size=(2000, len(vals)))].mean(axis=1)
            ci = np.quantile(draws, [0.025, 0.975]).tolist()
        band_means = {
            b: float(fmean(fmean(vs) for vs in gmap.values()))
            for b, gmap in sorted(by_band_metric_group[metric].items())
        }
        entry = {
            "groups": len(vals),
            "group_macro_mean": float(vals.mean()),
            "group_median": float(np.median(vals)),
            "bootstrap_ci95": ci,
        }
        if band_means:
            entry["by_length_band"] = band_means
            entry["length_band_equal_mean"] = float(fmean(band_means.values()))
        summary["metrics"][metric] = entry
    return summary


def select_test_rows(manifest_path, lt30_only=False):
    rows = manifest(manifest_path)
    selected = [r for r in rows if r["split"] == "test"]
    if lt30_only:
        selected = [
            r
            for r in selected
            if str(r.get("lt30_to_train", "")).lower() in {"true", "1"}
        ]
    if not selected:
        raise ValueError("Empty benchmark test split")
    raw_hash = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    eff_hash = (
        hashlib.sha256(f"{raw_hash}:lt30".encode()).hexdigest()
        if lt30_only
        else raw_hash
    )
    return rows, selected, eff_hash


def cmd_polymer(args):
    all_rows, selected, split_hash = select_test_rows(args.manifest, args.lt30_only)
    # Estimate empirical amino-acid background from training split for composition_prior.
    aa_counts = np.ones(20, dtype=np.float64)
    for r in all_rows:
        if r["split"] == "train":
            with np.load(r["path"], allow_pickle=False) as d:
                vals, cnts = np.unique(d["seq_target"], return_counts=True)
                aa_counts[vals] += cnts
    aa_prior = torch.tensor(aa_counts / aa_counts.sum(), dtype=torch.float32)
    props = torch.tensor(RESIDUE_PARAMETERS, dtype=torch.float32)

    records = []
    for i, row in enumerate(selected):
        s = load(row["path"], "cpu", task=args.task)
        rng = torch.Generator().manual_seed(args.seed + i)
        avail = int((s["role"] == 0).sum().item())
        req_kobs = min(args.kobs, avail)
        ids, _, held = draw(s, req_kobs, args.slots, rng)
        eval_unk = ~s["seq_known_mask"]
        seq_metrics = {}
        seq_for_3d = s["seq_target"].clone()
        if args.task in (2, 3) and eval_unk.any():
            n = len(seq_for_3d)
            post = aa_prior[None].expand(n, 20).clone()
            post[~eval_unk] = F.one_hot(s["seq_target"][~eval_unk], 20).float()
            picks = torch.multinomial(aa_prior, int(eval_unk.sum().item()), replacement=True, generator=rng)
            seq_for_3d[eval_unk] = picks
            p_u = post[eval_unk].clamp_min(1e-30)
            y_u = s["seq_target"][eval_unk]
            eye = F.one_hot(y_u, 20).float()
            pat_gen = polymer_descriptors(F.one_hot(seq_for_3d, 20).float(), props)
            pat_ref = polymer_descriptors(F.one_hot(s["seq_target"], 20).float(), props)
            seq_metrics = {
                "unknown_residues": int(eval_unk.sum().item()),
                "seq_nll": float(-p_u[torch.arange(len(y_u)), y_u].log().mean()),
                "seq_brier": float((post[eval_unk] - eye).square().sum(-1).mean()),
                "seq_recovery": float((post[eval_unk].argmax(-1) == y_u).float().mean()),
                "scd_mae": float((pat_gen[0] - pat_ref[0]).abs()),
                "shd_mae": float((pat_gen[1] - pat_ref[1]).abs()),
                "sampled_sequence": "".join(ALPHABET[int(t)] for t in seq_for_3d.tolist()),
            }
        pred = generate_polymer_chain(
            seq_for_3d,
            args.slots,
            "flory_saw" if args.method == "composition_prior" else args.method,
            rng,
            template=s.get("template"),
            region_id=s["region_id"],
            obs_ca=s["ca"][ids] if len(ids) else None,
        )
        m = evaluate_ensemble_predictions(pred, None, s, held, ids)
        rec = {
            "file": row["path"].name,
            "group": row["group"],
            "cell_id": f"baseline_{args.method}",
            "task": args.task,
            "length": int(len(s["seq_target"])),
            "split_hash": split_hash,
            "lt30_only": bool(args.lt30_only),
            "seed": args.seed,
            "train_tokens": 0,
            "slots": args.slots,
            "requested_kobs": args.kobs,
            "actual_kobs": req_kobs,
            "parameter_count": 1,
            "nfe": 1,
            "frame_manifest_hash": hashlib.sha256(
                json.dumps([args.seed + i, s["frame_id"].tolist(), s["role"].tolist()]).encode()
            ).hexdigest(),
            **seq_metrics,
            **m,
        }
        records.append(rec)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(json.dumps({"baseline": args.method, **summarize_records(records, args.seed)}, indent=2))


def cmd_external_ensemble(args):
    _, selected, split_hash = select_test_rows(args.manifest, args.lt30_only)
    starling_gen = None
    if args.starling:
        from starling import generate as starling_gen

    records = []
    for i, row in enumerate(selected):
        s = load(row["path"], "cpu", task=args.task)
        rng = torch.Generator().manual_seed(args.seed + i)
        ids, _, held = draw(s, 0, args.slots, rng)
        n = len(s["seq_target"])
        seq_str = "".join(ALPHABET[int(t)] for t in s["seq_target"].tolist())
        if starling_gen is not None:
            ens = starling_gen(seq_str, conformations=args.slots, return_structures=False)
            if isinstance(ens, dict):
                ens = next(iter(ens.values()))
            ca_np = np.asarray(ens.trajectory.xyz if hasattr(ens, "trajectory") else ens, dtype=np.float32)
            if ca_np.max() < 25.0 and np.linalg.norm(np.diff(ca_np[0], axis=0), axis=-1).mean() < 1.0:
                ca_np = ca_np * 10.0  # nm -> A safeguard
            bb_np = None
        else:
            ca_np, bb_np = load_external_prediction(args.pred_dir, row, expected_len=n)
            if len(ca_np) > args.slots:
                picks = torch.randperm(len(ca_np), generator=rng)[: args.slots].numpy()
                ca_np = ca_np[picks]
                if bb_np is not None:
                    bb_np = bb_np[picks]
        pred = torch.as_tensor(ca_np, dtype=torch.float32)
        bb_pred = torch.as_tensor(bb_np, dtype=torch.float32) if bb_np is not None else None
        if (s["region_id"] > 0).any() and "template" in s:
            mask = torch.ones((len(pred), n), dtype=torch.bool)
            if bb_pred is not None:
                pred, bb_pred = align_target_frames(
                    pred, s["region_id"], s["template"], mask, bb=bb_pred
                )
            else:
                pred = align_target_frames(pred, s["region_id"], s["template"], mask)
        else:
            shift = pred.mean(1, keepdim=True)
            pred = pred - shift
            if bb_pred is not None:
                bb_pred = bb_pred - shift[:, :, None, :]
        m = evaluate_ensemble_predictions(pred, bb_pred, s, held, ids)
        records.append(
            {
                "file": row["path"].name,
                "group": row["group"],
                "cell_id": args.method_name,
                "task": args.task,
                "length": int(n),
                "split_hash": split_hash,
                "lt30_only": bool(args.lt30_only),
                "seed": args.seed,
                "slots": int(len(pred)),
                **m,
            }
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(json.dumps({"method": args.method_name, **summarize_records(records, args.seed)}, indent=2))


def _band_for_length(length):
    if length <= 39:
        return "24-39"
    if length <= 59:
        return "40-59"
    if length <= 89:
        return "60-89"
    return "90-149"


def cmd_replicate_floor(args):
    rep_dir = Path(args.release_root).resolve() / "replicates_100"
    baseline = json.loads((rep_dir / "replicate_noise_baseline.json").read_text())
    manifest_rows = [
        json.loads(line)
        for line in (rep_dir / "replicate_manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    by_band = defaultdict(lambda: defaultdict(list))
    evaluated = 0
    for row in manifest_rows:
        traj_path = rep_dir / row["trajectory"]
        if not traj_path.is_file():
            traj_path = rep_dir / "samples" / Path(row["trajectory"]).name
        with np.load(traj_path, allow_pickle=False) as d:
            ref_ca = torch.as_tensor(d["ca_A"], dtype=torch.float32)
        n = ref_ca.size(1)
        try:
            pred_np, _ = load_external_prediction(args.pred_dir, row, expected_len=n)
        except FileNotFoundError:
            if args.allow_partial:
                continue
            raise
        pred = center(torch.as_tensor(pred_np, dtype=torch.float32))
        ref_ca = center(ref_ca)
        w = torch.ones(len(ref_ca)) / len(ref_ca)
        ree = lambda x: torch.linalg.vector_norm(x[:, 0] - x[:, -1], dim=-1)
        rg_w1 = wasserstein(rg(pred), rg(ref_ca), w)
        ree_w1 = wasserstein(ree(pred), ree(ref_ca), w)
        sep_mask = torch.triu(torch.ones((n, n), dtype=torch.bool), diagonal=3)
        d_pred = torch.cdist(pred, pred)
        d_ref = torch.cdist(ref_ca, ref_ca)
        mean_mae = float((d_pred.mean(0) - d_ref.mean(0))[sep_mask].abs().mean())
        var_mae = float(
            (d_pred.var(0, unbiased=False) - d_ref.var(0, unbiased=False))[sep_mask]
            .abs()
            .mean()
        )
        for band in ("all", _band_for_length(n)):
            by_band[band]["rg_w1_A"].append(rg_w1)
            by_band[band]["ree_w1_A"].append(ree_w1)
            by_band[band]["distance_mean_mae_A"].append(mean_mae)
            by_band[band]["distance_variance_mae_A2"].append(var_mae)
        evaluated += 1

    report = {"evaluated_proteins": evaluated, "by_length": {}}
    for band, metrics in by_band.items():
        floor = baseline.get("by_length", {}).get(band, {}).get("metrics", {})
        band_out = {}
        for mname, vals in metrics.items():
            m_mean = fmean(vals)
            f_mean = floor.get(mname, {}).get("mean")
            band_out[mname] = {
                "mean": m_mean,
                "median": median(vals),
                "replicate_floor_mean": f_mean,
                "ratio_to_floor": (m_mean / f_mean) if f_mean else None,
            }
        report["by_length"][band] = {"proteins": len(next(iter(metrics.values()), [])), "metrics": band_out}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def _load_designs_map(designs_path):
    """Parse designed sequences from RouseAtlas test.jsonl, custom JSONL, or FASTA."""
    path = Path(designs_path)
    text = path.read_text().strip()
    out = {}
    if text.startswith(">"):
        cur_id, chunks = None, []
        for line in text.splitlines():
            line = line.strip()
            if line.startswith(">"):
                if cur_id and chunks:
                    out[cur_id] = "".join(chunks)
                cur_id = line[1:].split()[0]
                chunks = []
            elif line:
                chunks.append(line)
        if cur_id and chunks:
            out[cur_id] = "".join(chunks)
        return out
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        seq = r.get("sampled_sequence") or r.get("designed_sequence") or r.get("sequence")
        key = r.get("file") or r.get("record_id") or r.get("id")
        if key and seq:
            out[str(key)] = seq
            out[Path(str(key)).stem] = seq
    return out


def _load_openmm_simulator(release_root):
    rep_py = Path(release_root).resolve() / "replicates_100/replicate.py"
    if not rep_py.is_file():
        raise FileNotFoundError(f"Could not locate {rep_py} for OpenMM CALVADOS2 oracle")
    sys.path.insert(0, str(rep_py.parent))
    spec = importlib.util.spec_from_file_location("rouseatlas_openmm_rep", rep_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.simulate


def cmd_oracle_md(args):
    _, selected, _ = select_test_rows(args.manifest, args.lt30_only)
    designs = _load_designs_map(args.designs)
    openmm_sim = (
        _load_openmm_simulator(args.release_root)
        if args.simulator == "openmm"
        else None
    )
    props = torch.tensor(RESIDUE_PARAMETERS, dtype=torch.float32)
    records = []
    for i, row in enumerate(selected[: args.max_targets]):
        seq_str = designs.get(row["path"].name) or designs.get(row["path"].stem) or designs.get(row.get("record_id", ""))
        if seq_str is None:
            continue
        s = load(row["path"], "cpu", task=args.task)
        # Enforce known folded-domain sequence if Task 3.
        seq_tok = encode_sequence(seq_str)
        known = s["seq_known_mask"]
        seq_tok = torch.where(known, s["seq_target"], seq_tok)
        seq_clean = "".join(ALPHABET[int(t)] for t in seq_tok.tolist())
        _, _, held = draw(s, 0, args.slots, torch.Generator().manual_seed(args.seed + i))
        if openmm_sim is not None:
            ca_nm_or_A = openmm_sim(
                seq_clean, True, True, args.seed + i, args.platform, frames=args.frames
            )
            if isinstance(ca_nm_or_A, tuple):
                ca_nm_or_A = ca_nm_or_A[0]
            ca_arr = np.asarray(ca_nm_or_A, dtype=np.float32)
            pred = center(torch.as_tensor(ca_arr, dtype=torch.float32))
        else:
            pred = generate_polymer_chain(
                seq_tok,
                args.frames,
                "flory_saw",
                torch.Generator().manual_seed(args.seed + i),
                template=s.get("template"),
                region_id=s["region_id"],
            )
        true = s["ca"][held]
        w, _ = block_weights(s, held)
        mean_t, _, _ = targets(s, held)
        pair = torch.triu(torch.ones_like(mean_t, dtype=torch.bool), 1)
        emp = sum(torch.cdist(x, x) for x in pred) / len(pred)
        ree = lambda x: torch.linalg.vector_norm(x[:, 0] - x[:, -1], dim=-1)
        pat_gen = polymer_descriptors(F.one_hot(seq_tok, 20).float(), props)
        pat_ref = polymer_descriptors(F.one_hot(s["seq_target"], 20).float(), props)
        records.append(
            {
                "file": row["path"].name,
                "group": row["group"],
                "oracle_simulator": args.simulator,
                "oracle_rg_w1": wasserstein(rg(pred), rg(true), w),
                "oracle_ree_w1": wasserstein(ree(pred), ree(true), w),
                "oracle_mean_distance_mae": float((emp - mean_t)[pair].abs().mean()),
                "scd_mae": float((pat_gen[0] - pat_ref[0]).abs()),
                "shd_mae": float((pat_gen[1] - pat_ref[1]).abs()),
            }
        )
    summary = {"simulator": args.simulator, **summarize_records(records, args.seed)}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


@torch.no_grad()
def _sample_blind_from_sequence(model, seq_str, slots, nfe, seed, device, plm_cache=None):
    seed_all(seed)
    seq_tok = encode_sequence(seq_str, device=device)
    n = len(seq_tok)
    empty = torch.zeros(0, n, 3, device=device)
    obs = features(
        empty, seq_tok.new_empty(0, n, dtype=torch.bool), empty.new_empty(0), "none"
    )
    bb_obs = (
        (
            torch.zeros(n, 5, device=device, dtype=torch.float32),
            torch.zeros(n, n, 1, device=device, dtype=torch.float32),
        )
        if model.cfg.backbone
        else None
    )
    plm_feat = None
    if plm_cache is not None and getattr(model.cfg, "plm_dim", 0) > 0:
        from .plm import load_plm_features

        plm_feat = load_plm_features(plm_cache, seq_tok, None, device, model.cfg.plm_dim)
    seq_state = None
    if model.cfg.sequence != "fixed":
        seq_state = {
            "p_in": F.one_hot(seq_tok, 20).float(),
            "known_mask": torch.ones(n, dtype=torch.bool, device=device),
            "precision": torch.ones(n, dtype=torch.float32, device=device),
            "is_masked": torch.zeros(n, dtype=torch.float32, device=device),
        }
    s_stub = {
        "seq_target": seq_tok,
        "source_ff_id": torch.tensor(2 if model.cfg.backbone else 0, device=device),
        "ca": torch.zeros(1, n, 3, device=device),
    }
    pred, _, bb_pred = sample(
        model,
        s_stub,
        obs,
        slots,
        nfe,
        domain=None,
        seq_state=seq_state,
        bb_obs=bb_obs,
        return_bb=True,
        plm_feat=plm_feat,
    )
    return pred.cpu(), (None if bb_pred is None else bb_pred.cpu())


def cmd_wetlab(args):
    wet_dir = Path(args.release_root).resolve() / "wetlab_priority"
    missing_predictions = []
    model = None
    eff_plm_cache = args.plm_cache
    if args.checkpoint is not None:
        model, state = restored(args)
        if eff_plm_cache is None and state.get("plm_cache"):
            cand = Path(state["plm_cache"])
            if cand.is_dir():
                eff_plm_cache = cand

    # 1. PED evaluation with protein-level macro-averaging
    ped_rows = [
        json.loads(line)
        for line in (wet_dir / "ped_manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]
    ped_scores = []
    strata_ca = defaultdict(lambda: defaultdict(list))
    strata_bb = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(ped_rows):
        npz_path = wet_dir / row["path"]
        with np.load(npz_path, allow_pickle=False) as d:
            true_ca = center(torch.as_tensor(d["ca"], dtype=torch.float32))
            w = torch.as_tensor(d["weights"], dtype=torch.float32)
            w = w / w.sum()
            true_bb = (
                torch.as_tensor(d["bb_ncaco"], dtype=torch.float32)
                if ("bb_ncaco" in d and "bb_ncaco" in row.get("scoring_geometries", []))
                else None
            )
            if true_bb is not None:
                true_bb = true_bb - torch.as_tensor(d["ca"], dtype=torch.float32).mean(
                    1, keepdim=True
                )[:, :, None, :]
        seq_str = row["sequence"]
        if model is not None:
            pred_ca, pred_bb = _sample_blind_from_sequence(
                model, seq_str, args.slots, args.nfe, args.seed + i, args.device, eff_plm_cache
            )
        else:
            key_row = {"path": row["path"], "record_id": row["ensemble_id"].replace("::", "_")}
            try:
                ca_np, bb_np = load_external_prediction(args.pred_dir, key_row, expected_len=len(seq_str))
            except FileNotFoundError:
                if not getattr(args, "allow_partial", False):
                    raise
                missing_predictions.append({"kind": "PED", "id": row["ensemble_id"], "length": len(seq_str)})
                continue
            shift = ca_np.mean(1, keepdims=True)
            pred_ca = torch.as_tensor(ca_np - shift, dtype=torch.float32)
            pred_bb = (
                torch.as_tensor(bb_np - shift[:, :, None, :], dtype=torch.float32)
                if bb_np is not None
                else None
            )
        ree = lambda x: torch.linalg.vector_norm(x[:, 0] - x[:, -1], dim=-1)
        sm = structural_metrics(pred_ca, true_ca, w)
        d_true = sum(a * torch.cdist(x, x) for a, x in zip(w, true_ca))
        d_pred = sum(torch.cdist(x, x) for x in pred_ca) / len(pred_ca)
        pair = torch.triu(torch.ones_like(d_true, dtype=torch.bool), 1)
        entry = {
            "ensemble_id": row["ensemble_id"],
            "protein_group": row["protein_group"],
            "stratum": "modified" if row.get("modifications") else "unmodified",
            **sm,
            "rg_w1": wasserstein(rg(pred_ca), rg(true_ca), w),
            "ree_w1": wasserstein(ree(pred_ca), ree(true_ca), w),
            "sampled_mean_distance_mae": float((d_pred - d_true)[pair].abs().mean()),
        }
        for k in ("rg_w1", "ree_w1", "sampled_mean_distance_mae", "nonbonded_ca_clash_rate"):
            strata_ca[(entry["stratum"], k)][row["protein_group"]].append(entry[k])
        if true_bb is not None and pred_bb is not None:
            bbm = backbone_metrics(pred_bb, true_bb, w)
            entry.update(bbm)
            for k, v in bbm.items():
                strata_bb[(entry["stratum"], k)][row["protein_group"]].append(v)
        ped_scores.append(entry)

    ped_summary = {"ca": {}, "bb_ncaco": {}}
    for (stratum, metric), prot_map in strata_ca.items():
        p_means = {p: fmean(vs) for p, vs in sorted(prot_map.items())}
        ped_summary["ca"].setdefault(stratum, {})[metric] = {
            "proteins": len(p_means),
            "protein_macro_mean": fmean(p_means.values()),
            "protein_means": p_means,
        }
    for (stratum, metric), prot_map in strata_bb.items():
        p_means = {p: fmean(vs) for p, vs in sorted(prot_map.items())}
        ped_summary["bb_ncaco"].setdefault(stratum, {})[metric] = {
            "proteins": len(p_means),
            "protein_macro_mean": fmean(p_means.values()),
            "protein_means": p_means,
        }

    # 2. PeptoneDB-SAXS blind X-ray curve evaluation
    saxs_summary = {}
    saxs_manifest = wet_dir / "saxs_scoring_manifest.jsonl"
    saxs_annot = wet_dir / "saxs_annotations.jsonl"
    saxs_meta = wet_dir / "saxs_source_metadata.jsonl"
    if saxs_manifest.is_file() and saxs_annot.is_file():
        seq_by_acc = {
            r["accession"]: r["sequence"]
            for r in map(json.loads, saxs_annot.read_text().splitlines())
            if r.get("sequence")
        }
        unit_by_acc = {}
        if saxs_meta.is_file():
            unit_by_acc = {
                r["accession"]: r.get("recommended_cli_q_unit", "angstrom^-1")
                for r in map(json.loads, saxs_meta.read_text().splitlines())
            }
        chi2_by_class = defaultdict(list)
        saxs_rows = [
            json.loads(line)
            for line in saxs_manifest.read_text().splitlines()
            if line.strip()
        ]
        eligible = [r for r in saxs_rows if r.get("eligible_for_s01_xray_scoring", False)]
        if args.max_saxs is not None:
            eligible = eligible[: args.max_saxs]
        for j, row in enumerate(eligible):
            acc = row["accession"]
            seq_str = seq_by_acc.get(acc)
            if not seq_str:
                continue
            curve_path = wet_dir / row["curve"]
            q, intensity, sigma = np.loadtxt(curve_path, ndmin=2).T
            if unit_by_acc.get(acc, "angstrom^-1") == "nm^-1":
                q = q / 10.0
            if model is not None:
                pred_ca, _ = _sample_blind_from_sequence(
                    model,
                    seq_str,
                    args.slots,
                    args.nfe,
                    args.seed + 1000 + j,
                    args.device,
                    eff_plm_cache,
                )
                ca_arr = pred_ca.numpy()
            else:
                try:
                    ca_arr, _ = load_external_prediction(
                        args.pred_dir, {"path": row["curve"], "record_id": acc}, expected_len=len(seq_str)
                    )
                except FileNotFoundError:
                    if not getattr(args, "allow_partial", False):
                        raise
                    missing_predictions.append({"kind": "SAXS", "id": acc, "length": len(seq_str)})
                    continue
            pred_curve = debye(ca_arr, q)
            fit_res = fit_curve(pred_curve, intensity, sigma, background=True)
            cls_name = row.get("structural_domain_class", "unresolved")
            chi2_by_class[cls_name].append(fit_res["reduced_chi2"])
            chi2_by_class["all_eligible_xray"].append(fit_res["reduced_chi2"])
        for cls_name, vals in sorted(chi2_by_class.items()):
            saxs_summary[cls_name] = {
                "curves": len(vals),
                "median_reduced_chi2": float(median(vals)),
                "mean_reduced_chi2": float(fmean(vals)),
            }

    out_payload = {"ped_summary": ped_summary, "ped_ensembles": ped_scores, "saxs_summary": saxs_summary,
                   "missing_predictions": missing_predictions, "partial": bool(missing_predictions)}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(json.dumps({"ped_summary": ped_summary, "saxs_summary": saxs_summary}, indent=2))


def cmd_probe_baseline(args):
    rows = manifest(args.manifest)
    props = torch.tensor(RESIDUE_PARAMETERS, dtype=torch.float32)
    sets = {}
    test_groups = []
    for row in rows:
        if (
            args.lt30_only
            and row["split"] == "test"
            and str(row.get("lt30_to_train", "")).lower() not in {"true", "1"}
        ):
            continue
        with np.load(row["path"], allow_pickle=False) as archive:
            seq = torch.as_tensor(archive["seq_target"], dtype=torch.int64)
            labels = torch.as_tensor(archive[args.task]).float()
        if args.baseline == "biophysics":
            onehot = F.one_hot(seq, 20).float()
            res_phys = onehot @ props
            scd, shd = baseline_polymer_descriptors(onehot, props)
            q = res_phys[:, 0]
            fcr = q.abs().mean()
            ncpr = q.mean()
            lnorm = torch.tensor(math.log1p(len(seq)) / 6.0)
            glob = torch.stack((scd, shd, fcr, ncpr, lnorm))[None].expand(len(seq), 5)
            emb = torch.cat((onehot, res_phys, glob), dim=-1)
        else:
            if args.plm_cache is None:
                raise ValueError("--baseline plm requires --plm-cache")
            from .plm import load_plm_features

            emb = load_plm_features(args.plm_cache, seq, None, "cpu")
        if args.task == "albatross":
            emb = emb.mean(0, keepdim=True)
            labels = labels.reshape(1, -1)
            if row["split"] == "test":
                test_groups.append(row.get("group", str(row["path"])))
        else:
            labels = labels.reshape(-1, 1)
        sets.setdefault(row["split"], []).append((emb, labels))

    if args.task == "joint_protected_v1" and (
        args.prior is None or not 0 < args.prior < 1
    ):
        raise ValueError("Supply --prior from an external estimate for nnPU")
    _, result = fit_linear_probe(
        sets, test_groups, args.task, args.prior, args.epochs, args.seed, args.patience
    )
    result["baseline"] = args.baseline
    result["lt30_only"] = bool(args.lt30_only)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def cmd_summarize(args):
    rows = [
        json.loads(line)
        for line in Path(args.jsonl).read_text().splitlines()
        if line.strip()
    ]
    summary = summarize_records(rows, args.seed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pol = sub.add_parser("polymer")
    pol.add_argument("--manifest", required=True, type=Path)
    pol.add_argument(
        "--method",
        choices=("gaussian_chain", "flory_saw", "obs_bootstrap", "composition_prior"),
        default="flory_saw",
    )
    pol.add_argument("--task", type=int, choices=(1, 2, 3), default=1)
    pol.add_argument("--kobs", type=int, default=8)
    pol.add_argument("--slots", type=int, default=8)
    pol.add_argument("--seed", type=int, default=2026)
    pol.add_argument("--lt30-only", action="store_true")
    pol.add_argument("--out", type=Path)

    ext = sub.add_parser("external-ensemble")
    ext.add_argument("--manifest", required=True, type=Path)
    src = ext.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred-dir", type=Path)
    src.add_argument("--starling", action="store_true")
    ext.add_argument("--method-name", default="external_baseline")
    ext.add_argument("--task", type=int, choices=(1, 3), default=1)
    ext.add_argument("--slots", type=int, default=8)
    ext.add_argument("--seed", type=int, default=2026)
    ext.add_argument("--lt30-only", action="store_true")
    ext.add_argument("--out", type=Path)

    rep = sub.add_parser("replicate-floor")
    rep.add_argument("--release-root", required=True, type=Path)
    rep.add_argument("--pred-dir", required=True, type=Path)
    rep.add_argument("--allow-partial", action="store_true")
    rep.add_argument("--out", type=Path)

    orc = sub.add_parser("oracle-md")
    orc.add_argument("--manifest", required=True, type=Path)
    orc.add_argument("--designs", required=True, type=Path)
    orc.add_argument(
        "--simulator", choices=("openmm", "flory_saw"), default="openmm"
    )
    orc.add_argument("--release-root", type=Path)
    orc.add_argument("--task", type=int, choices=(2, 3), default=2)
    orc.add_argument("--frames", type=int, default=250)
    orc.add_argument("--slots", type=int, default=8)
    orc.add_argument("--platform", default="CUDA")
    orc.add_argument("--max-targets", type=int, default=100)
    orc.add_argument("--seed", type=int, default=2026)
    orc.add_argument("--lt30-only", action="store_true")
    orc.add_argument("--out", type=Path)

    wet = sub.add_parser("wetlab")
    wet.add_argument("--release-root", required=True, type=Path)
    wsrc = wet.add_mutually_exclusive_group(required=True)
    wsrc.add_argument("--checkpoint", type=Path)
    wsrc.add_argument("--pred-dir", type=Path)
    wet.add_argument("--plm-cache", type=Path)
    wet.add_argument("--slots", type=int, default=32)
    wet.add_argument("--nfe", type=int, default=32)
    wet.add_argument("--max-saxs", type=int)
    wet.add_argument("--allow-partial", action="store_true", help="Explicitly report missing predictions and score available holdouts")
    wet.add_argument("--seed", type=int, default=2026)
    wet.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    wet.add_argument("--out", type=Path)

    prb = sub.add_parser("probe-baseline")
    prb.add_argument("--manifest", required=True, type=Path)
    prb.add_argument(
        "--task", choices=("albatross", "joint_protected_v1"), required=True
    )
    prb.add_argument("--baseline", choices=("biophysics", "plm"), required=True)
    prb.add_argument("--plm-cache", type=Path)
    prb.add_argument("--prior", type=float)
    prb.add_argument("--epochs", type=int, default=100)
    prb.add_argument("--patience", type=int, default=10)
    prb.add_argument("--seed", type=int, default=2026)
    prb.add_argument("--lt30-only", action="store_true")
    prb.add_argument("--out", type=Path)

    sm = sub.add_parser("summarize")
    sm.add_argument("jsonl", type=Path)
    sm.add_argument("--seed", type=int, default=2026)
    sm.add_argument("--out", type=Path)

    args = p.parse_args()
    dispatch = {
        "polymer": cmd_polymer,
        "external-ensemble": cmd_external_ensemble,
        "replicate-floor": cmd_replicate_floor,
        "oracle-md": cmd_oracle_md,
        "wetlab": cmd_wetlab,
        "probe-baseline": cmd_probe_baseline,
        "summarize": cmd_summarize,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
