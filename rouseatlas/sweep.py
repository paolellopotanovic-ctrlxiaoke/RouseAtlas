"""Launch declared experiment cells across Tasks 1, 2, and 3 with paired schedules."""

import argparse
import subprocess
import sys
from pathlib import Path

import torch

from .cli import infer_surface_dim
from .data import manifest
from .matrix import cells
from .model import Config, EnsemblePosterior


def choose_width(cell, target, tolerance, surface_dim=0):
    candidates = []
    with torch.device("meta"):
        for width in range(
            64 if cell.mixer == "mamba2" else 16,
            513,
            64 if cell.mixer == "mamba2" else 8,
        ):
            model = EnsemblePosterior(
                Config(
                    width=width,
                    core=cell.core,
                    loops=cell.loops,
                    mixer=cell.mixer,
                    prior=cell.prior,
                    level=cell.level,
                    communicate=cell.topology == "C",
                    physics=cell.physics,
                    surface_dim=surface_dim,
                    sequence=cell.sequence,
                    backbone=cell.backbone,
                )
            )
            count = sum(p.numel() for p in model.parameters())
            candidates.append((max(count, target) / min(count, target), width))
    ratio, width = min(candidates)
    if ratio > 1 + tolerance:
        raise ValueError(
            f"Closest width {width} misses parameter budget by {ratio - 1:.1%}"
        )
    return width


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    p.add_argument("--cells", nargs="+", required=True)
    p.add_argument("--suite", choices=("controlled", "full"), default="controlled")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--nfe", type=int, default=32)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--target-params", type=int)
    p.add_argument("--tolerance", type=float, default=0.025)
    p.add_argument("--surface-dim", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--valid-every", type=int, default=50)
    args = p.parse_args()
    if args.target_params is not None and args.target_params < 1:
        p.error("target-params must be positive")
    wanted = set(args.cells)
    selected = [
        c for t in (1, 2, 3) for c in cells(t, args.suite) if c.record()["id"] in wanted
    ]
    if len(selected) != len(wanted):
        raise ValueError("Unknown experiment cell")
    train_rows = [r for r in manifest(args.manifest) if r["split"] == "train"]
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "rouseatlas.cli"]
    for c in selected:
        key = c.record()["id"]
        eff_surf = (
            infer_surface_dim(train_rows, c, args.surface_dim)
            if train_rows
            else args.surface_dim
        )
        width = (
            choose_width(c, args.target_params, args.tolerance, eff_surf)
            if args.target_params
            else args.width
        )
        for seed in args.seeds:
            folder = args.out / f"{key}-{seed}"
            common = [
                "--manifest",
                str(args.manifest),
                "--device",
                args.device,
                "--slots",
                str(args.slots),
                "--seed",
                str(seed),
            ]
            subprocess.run(
                cmd
                + [
                    "train",
                    "--surface-dim",
                    str(args.surface_dim),
                    "--grad-accum",
                    str(args.grad_accum),
                    "--workers",
                    str(args.workers),
                    "--warmup-steps",
                    str(args.warmup_steps),
                    "--patience",
                    str(args.patience),
                    "--valid-every",
                    str(args.valid_every),
                    "--out",
                    str(folder),
                    "--steps",
                    str(args.steps),
                    "--suite",
                    args.suite,
                    "--cell",
                    key,
                    "--width",
                    str(width),
                ]
                + common,
                check=True,
            )
            with (folder / "test.jsonl").open("w") as out:
                subprocess.run(
                    cmd
                    + [
                        "eval",
                        "--checkpoint",
                        str(folder / "model.pt"),
                        "--nfe",
                        str(args.nfe),
                    ]
                    + common,
                    stdout=out,
                    check=True,
                )


if __name__ == "__main__":
    main()
