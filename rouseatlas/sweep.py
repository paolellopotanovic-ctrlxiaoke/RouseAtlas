"""Launch declared forward cells with identical data schedules and evaluation NFE."""

import argparse
import subprocess
import sys
from pathlib import Path

import torch

from .matrix import cells
from .model import Config, EnsemblePosterior


def choose_width(cell, target, tolerance):
    candidates = []
    with torch.device("meta"):
        for width in range(
            64 if cell.mixer == "mamba2" else 16,
            513,
            64 if cell.mixer == "mamba2" else 8,
        ):
            model = EnsemblePosterior(
                Config(width=width, core=cell.core, mixer=cell.mixer)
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
    args = p.parse_args()
    if args.target_params is not None and args.target_params < 1:
        p.error("target-params must be positive")
    wanted = set(args.cells)
    selected = [c for c in cells(1, args.suite) if c.record()["id"] in wanted]
    if len(selected) != len(wanted):
        raise ValueError("Unknown or non-forward cell")
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "rouseatlas.cli"]
    for c in selected:
        key = c.record()["id"]
        width = (
            choose_width(c, args.target_params, args.tolerance)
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
