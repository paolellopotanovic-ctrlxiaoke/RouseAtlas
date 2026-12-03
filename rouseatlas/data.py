"""One unpadded chain per NPZ. A manifest assigns whole homology groups to splits."""

import csv
from pathlib import Path

import numpy as np
import torch

from .release import release_root


def manifest(path):
    path = Path(path).resolve()
    if "NORMALIZED_DATA_v2" in path.parts:
        raise ValueError("Use ROUSEATLAS_V45 for RouseAtlas experiments")
    root = release_root(path)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assignments = {}
    paths = set()
    for row in rows:
        group, split = row["group"], row["split"]
        if (
            not group
            or split not in {"train", "valid", "test"}
            or assignments.setdefault(group, split) != split
        ):
            raise ValueError("Invalid or cross-split homology group")
        row["path"] = (path.parent / row["path"]).resolve()
        if root is not None and not row["path"].is_relative_to(root):
            raise ValueError("Sample path escapes ROUSEATLAS_V45")
        if row["path"] in paths:
            raise ValueError("Duplicate source path")
        paths.add(row["path"])
        if row.get("sample_weight") not in (None, ""):
            w = float(row["sample_weight"])
            if not np.isfinite(w) or w <= 0.0:
                raise ValueError("Invalid sample_weight in manifest")
            row["sample_weight"] = w
    return rows


def load(path, device, task=1):
    with np.load(path, allow_pickle=False) as data:
        keys = (
            "seq_target",
            "region_id",
            "seq_known_mask",
            "source_ff_id",
            "ca",
            "ca_mask",
            "weights",
            "block",
            "role",
            "frame_id",
        )
        s = {k: torch.as_tensor(data[k], device=device) for k in keys}
        for k in (
            "domain_ref_ca",
            "mismatched_domain_ref_ca",
            "pose_clamped",
            "dom_surf_feat",
            "has_surf_mask",
            "bb_ncaco",
            "has_real_bb",
            "backmapped",
        ):
            if k in data:
                s[k] = torch.as_tensor(data[k], device=device)
        if "rho" in data:
            s["rho"] = torch.tensor(data["rho"], dtype=torch.float32, device=device)
    seq = s["seq_target"]
    n = seq.numel()
    if (
        seq.dtype != torch.int64
        or seq.shape != (n,)
        or n < 4
        or not ((seq >= 0) & (seq < 20)).all()
    ):
        raise ValueError("Invalid sequence tensor")
    if (
        s["region_id"].shape != (n,)
        or s["region_id"].dtype != torch.int64
        or torch.any(s["region_id"] < 0)
        or s["seq_known_mask"].shape != (n,)
        or s["seq_known_mask"].dtype != torch.bool
    ):
        raise ValueError("Invalid region or sequence mask tensor")
    if task == 1:
        s["seq_known_mask"] = torch.ones_like(s["seq_known_mask"], dtype=torch.bool)
    elif task == 3:
        if not (s["region_id"] > 0).any() or not (s["region_id"] == 0).any():
            raise ValueError("Task 3 requires both folded domain and target IDR residues")
        if not s["seq_known_mask"][s["region_id"] > 0].all():
            raise ValueError("Task 3 folded context domains must have known sequences")
        if s["seq_known_mask"].all():
            s["seq_known_mask"] = s["region_id"] > 0
    elif task in (0, 2) and s["seq_known_mask"].all():
        s["seq_known_mask"] = s["region_id"] > 0
    ca = s["ca"].float()
    frames = len(ca)
    mask = s["ca_mask"]
    if (
        ca.shape != (frames, n, 3)
        or mask.shape != (frames, n)
        or mask.dtype != torch.bool
        or not ca[mask].isfinite().all()
    ):
        raise ValueError("Invalid coordinates or validity mask")
    for key in ("weights", "block", "role", "frame_id"):
        if s[key].shape != (frames,):
            raise ValueError(f"Invalid {key}")
    if (
        s["frame_id"].unique().numel() != frames
        or s["source_ff_id"].ndim
        or not 0 <= int(s["source_ff_id"]) <= 4
    ):
        raise ValueError("Duplicate frames or invalid force field")
    role = s["role"]
    if (
        not ((role >= 0) & (role <= 2)).all()
        or not (s["weights"] > 0).all()
        or not s["weights"].isfinite().all()
    ):
        raise ValueError("Invalid roles or weights")
    for block in s["block"].unique():
        if role[s["block"] == block].unique().numel() != 1:
            raise ValueError("Trajectory block crosses roles")
    if not mask[role != 0].all() or (role == 1).sum() < 1 or (role == 2).sum() < 2:
        raise ValueError(
            "Expected complete, disjoint slot and statistics target blocks"
        )
    if "rho" in s:
        rho = s["rho"]
        if (
            rho.shape != (frames, frames)
            or not rho.isfinite().all()
            or not torch.allclose(rho, rho.T, atol=1e-5)
            or not torch.allclose(rho.diag(), torch.ones_like(rho.diag()))
            or torch.linalg.eigvalsh(rho).min() < -1e-4
        ):
            raise ValueError("Invalid frame correlation matrix")
    region = s["region_id"]
    bb = None
    raw_bb = None
    if "bb_ncaco" in s:
        from .context import observed_backbone

        raw_bb = s.pop("bb_ncaco").float()
        if raw_bb.shape != (frames, n, 4, 3) or not raw_bb[mask].isfinite().all():
            raise ValueError("Invalid 4-atom backbone coordinates")
        has_bb = bool(s.pop("has_real_bb", torch.tensor(False)).item())
        is_bm = bool(s.pop("backmapped", torch.tensor(False)).item())
        bb = observed_backbone(raw_bb, int(s["source_ff_id"]), has_bb, is_bm)
        s["has_valid_bb"] = torch.tensor(
            bool(has_bb and int(s["source_ff_id"]) in (2, 3) and not is_bm),
            device=device,
        )
    if (region > 0).any():
        from .context import align_target_frames, domain_templates

        if "domain_ref_ca" not in s or "pose_clamped" not in s:
            raise ValueError(
                "Domain conditions require independent reference and pose flag"
            )
        ref = s.pop("domain_ref_ca").float()
        flag = s["pose_clamped"]
        if (
            ref.shape != (n, 3)
            or not ref[region > 0].isfinite().all()
            or flag.ndim
            or flag.dtype != torch.bool
        ):
            raise ValueError("Invalid domain reference")
        s["template"] = domain_templates(ref, region, bool(flag))
        if "mismatched_domain_ref_ca" in s:
            wrong_ref = s.pop("mismatched_domain_ref_ca").float()
            if wrong_ref.shape != (n, 3) or not wrong_ref[region > 0].isfinite().all():
                raise ValueError("Invalid mismatched domain reference")
            s["mismatched_template"] = domain_templates(wrong_ref, region, bool(flag))
        if raw_bb is not None:
            ca_aligned, raw_bb = align_target_frames(
                ca, region, s["template"], mask, bb=raw_bb
            )
            if bb is not None and bool(s["has_valid_bb"].item()):
                bb = raw_bb.clone()
            ca = ca_aligned
        else:
            ca = align_target_frames(ca, region, s["template"], mask)
        if "dom_surf_feat" in s or "has_surf_mask" in s:
            surf = s.get("dom_surf_feat")
            valid = s.get("has_surf_mask")
            if (
                surf is None
                or valid is None
                or valid.shape != (n,)
                or valid.dtype != torch.bool
                or surf.ndim != 2
                or len(surf) != n
            ):
                raise ValueError("Invalid domain surface features")
            allowed = valid & (region > 0)
            if not surf[allowed].isfinite().all():
                raise ValueError("Invalid surface values")
            s["dom_surf_feat"] = torch.where(allowed[:, None], surf.float(), 0.0)
            s["has_surf_mask"] = allowed
    if bb is not None:
        s["bb_ncaco"] = bb
    if raw_bb is not None and raw_bb.abs().max().item() > 0.0:
        s["bb_stage0"] = raw_bb
    s["variable_kobs"] = torch.tensor(
        "allatom_bioemu_s08" in str(path), dtype=torch.bool, device=device
    )
    s["ca"] = ca
    return s


def block_weights(s, idx):
    weights = s["weights"][idx].float()
    weights = weights / weights.sum()
    concentration = (
        weights.square().sum()
        if "rho" not in s
        else weights @ s["rho"][idx[:, None], idx] @ weights
    )
    return weights, concentration


def draw(s, kobs, slots, generator):
    ids = torch.where(s["role"] == 0)[0]
    if kobs > len(ids):
        raise ValueError(
            f"Requested {kobs} observation frames; only {len(ids)} available"
        )
    chosen = torch.randperm(len(ids), generator=generator)[:kobs].to(ids.device)
    obs = ids[chosen]
    possible = torch.where(s["role"] == 1)[0]
    picks = torch.multinomial(
        s["weights"][possible].float().cpu(),
        slots,
        replacement=True,
        generator=generator,
    )
    return obs, possible[picks.to(ids.device)], torch.where(s["role"] == 2)[0]


def demo(folder, task=1):
    from .context import reconstruct_backbone

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(72 + task)
    with (folder / "manifest.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["path", "group", "split"])
        for i, split in enumerate(("train", "train", "valid", "test")):
            t, n = 80, (22 + i if task == 3 else 18 + i)
            step = rng.normal(size=(t, n, 3))
            coords = (
                (step / np.linalg.norm(step, axis=-1, keepdims=True) * 3.8)
                .cumsum(1)
                .astype("f4")
            )
            region = np.zeros(n, np.int64)
            known = np.ones(n, bool)
            extra = {}
            if task == 2:
                known[:] = False
            elif task == 3:
                region[:5] = 1
                region[-5:] = 2
                known = region > 0
                # Pin rigid domain shapes across frames so canonicalization is exact.
                ref_d1 = coords[0, :5].copy()
                ref_d2 = coords[0, -5:].copy()
                for f_idx in range(t):
                    coords[f_idx, :5] = ref_d1
                    coords[f_idx, -5:] = ref_d2 + rng.normal(scale=0.8, size=(1, 3)).astype("f4")
                extra.update(
                    domain_ref_ca=coords[0].copy(),
                    pose_clamped=np.array(False),
                    dom_surf_feat=rng.normal(size=(n, 6)).astype("f4"),
                    has_surf_mask=(region > 0),
                )
            bb = reconstruct_backbone(
                torch.from_numpy(coords),
                torch.from_numpy(rng.normal(scale=0.2, size=(t, n, 4)).astype("f4")),
            ).numpy()
            role = np.repeat([0, 1, 2], [64, 8, 8])
            name = f"walk-{i}.npz"
            np.savez(
                folder / name,
                ca=coords,
                seq_target=rng.integers(20, size=n, dtype=np.int64),
                ca_mask=np.ones((t, n), bool),
                region_id=region,
                seq_known_mask=known,
                weights=np.ones(t, "f4"),
                role=role,
                block=role,
                frame_id=np.arange(t),
                source_ff_id=np.array(2 if task == 3 else 0),
                bb_ncaco=bb,
                has_real_bb=np.array(True),
                backmapped=np.array(False),
                **extra,
            )
            table.writerow([name, f"walk-{i}", split])
