"""One unpadded chain per NPZ. A manifest assigns whole homology groups to splits."""

import csv
from pathlib import Path

import numpy as np
import torch


def manifest(path):
    path = Path(path)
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
        if row["path"] in paths:
            raise ValueError("Duplicate source path")
        paths.add(row["path"])
    return rows


def load(path, device):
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
        or torch.any(s["region_id"] != 0)
        or s["seq_known_mask"].shape != (n,)
        or s["seq_known_mask"].dtype != torch.bool
        or not s["seq_known_mask"].all()
    ):
        raise ValueError("Forward engine accepts fully specified free IDR chains")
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
        or not 0 <= int(s["source_ff_id"]) < 4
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


def demo(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(72)
    with (folder / "manifest.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["path", "group", "split"])
        for i, split in enumerate(("train", "train", "valid", "test")):
            t, n = 80, 18 + i
            step = rng.normal(size=(t, n, 3))
            coords = (
                (step / np.linalg.norm(step, axis=-1, keepdims=True) * 3.8)
                .cumsum(1)
                .astype("f4")
            )
            role = np.repeat([0, 1, 2], [64, 8, 8])
            name = f"walk-{i}.npz"
            np.savez(
                folder / name,
                ca=coords,
                seq_target=rng.integers(20, size=n, dtype=np.int64),
                ca_mask=np.ones((t, n), bool),
                region_id=np.zeros(n, np.int64),
                seq_known_mask=np.ones(n, bool),
                weights=np.ones(t, "f4"),
                role=role,
                block=role,
                frame_id=np.arange(t),
                source_ff_id=np.array(0),
            )
            table.writerow([name, f"walk-{i}", split])
