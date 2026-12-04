"""Launch declared experiment cells across Tasks 1, 2, and 3 with paired schedules."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from .cli import infer_surface_dim
from .data import manifest
from .matrix import cells
from .model import Config, EnsemblePosterior
from .release import TABLES, release_root, release_routes


def choose_width(cell, target, tolerance, surface_dim=0, plm_dim=0):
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
                    plm_dim=plm_dim,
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
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--manifest", type=Path)
    data.add_argument("--release-root", type=Path)
    p.add_argument("--dataset-variant", choices=tuple(TABLES), default="controlled")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    p.add_argument("--cells", nargs="+", required=True)
    p.add_argument("--suite", choices=("controlled", "full"), default="controlled")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--nfe", type=int, default=32)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--devices",
        nargs="+",
        help="Optional multi-GPU worker pool, e.g. --devices cuda:0 cuda:1",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--target-params", type=int)
    p.add_argument("--tolerance", type=float, default=0.025)
    p.add_argument("--surface-dim", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--train-window", type=int, default=0)
    p.add_argument("--window-overlap", type=int, default=128)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--valid-every", type=int, default=50)
    p.add_argument("--init-checkpoint", type=Path)
    p.add_argument("--plm-cache", type=Path)
    p.add_argument("--plm-dim", type=int, default=0)
    p.add_argument("--lt30-eval", action="store_true")
    args = p.parse_args()
    if args.target_params is not None and args.target_params < 1:
        p.error("target-params must be positive")
    wanted = set(args.cells)
    selected = [
        c for t in (1, 2, 3) for c in cells(t, args.suite) if c.record()["id"] in wanted
    ]
    if len(selected) != len(wanted):
        raise ValueError("Unknown experiment cell")
    if args.release_root:
        if args.suite != "controlled":
            p.error("The V4.5 release routes cover the controlled suite")
        routes = release_routes(args.release_root, args.dataset_variant)
        if not wanted <= routes.keys():
            p.error("Some cells have no route in this release variant")
    else:
        if (
            args.dataset_variant != "controlled"
            or release_root(args.manifest) is not None
            or "NORMALIZED_DATA_v2" in args.manifest.resolve().parts
        ):
            p.error("Use --release-root for V4.5 data")
        routes = {c.record()["id"]: (args.manifest, c.kobs, False) for c in selected}
    if args.dry_run:
        for key, (path, kobs, fixed) in routes.items():
            if key in wanted:
                print(
                    json.dumps(
                        dict(
                            cell=key,
                            manifest=str(path),
                            kobs=kobs,
                            fixed_steps=fixed,
                            steps=args.steps,
                            seeds=args.seeds,
                        )
                    )
                )
        return
    from concurrent.futures import ThreadPoolExecutor
    import queue
    import shutil

    train_sets = {}
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "rouseatlas.cli"]
    eff_plm_dim = args.plm_dim
    if eff_plm_dim == 0 and args.plm_cache is not None:
        from .plm import infer_plm_dim

        eff_plm_dim = infer_plm_dim(args.plm_cache)
    jobs = []
    for c in selected:
        key = c.record()["id"]
        path, kobs, fixed_steps = routes[key]
        if path not in train_sets:
            train_sets[path] = [r for r in manifest(path) if r["split"] == "train"]
        train_rows = train_sets[path]
        eff_surf = (
            infer_surface_dim(train_rows, c, args.surface_dim)
            if train_rows
            else args.surface_dim
        )
        width = (
            choose_width(c, args.target_params, args.tolerance, eff_surf, eff_plm_dim)
            if args.target_params
            else args.width
        )
        for seed in args.seeds:
            jobs.append((key, path, kobs, fixed_steps, width, seed))

    devices = list(args.devices) if args.devices else [args.device]
    dev_pool = queue.Queue()
    for dev in devices:
        dev_pool.put(dev)

    def run_job(job):
        key, path, kobs, fixed_steps, width, seed = job
        folder = args.out / f"{key}-{seed}"
        done_marker = folder / ("test_lt30.jsonl" if args.lt30_eval else "test.jsonl")
        if args.resume and done_marker.is_file() and done_marker.stat().st_size > 0:
            return
        if args.resume and folder.exists() and not (folder / "model.pt").is_file() and not (folder / "latest.pt").is_file():
            raise RuntimeError(f"Incomplete run has no optimizer checkpoint: {folder}")
        dev = dev_pool.get()
        try:
            common = [
                "--manifest",
                str(path),
                "--device",
                str(dev),
                "--slots",
                str(args.slots),
                "--seed",
                str(seed),
            ]
            plm_args = (
                ["--plm-cache", str(args.plm_cache)] if args.plm_cache is not None else []
            )
            complete = False
            if args.resume and (folder / "run.json").is_file():
                record = json.loads((folder / "run.json").read_text())
                complete = record.get("training_complete", False)
            if not (args.resume and complete and (folder / "model.pt").is_file()):
                subprocess.run(
                    cmd
                    + [
                        "train",
                        "--surface-dim",
                        str(args.surface_dim),
                        "--plm-dim",
                        str(eff_plm_dim),
                        "--grad-accum",
                        str(args.grad_accum),
                        "--workers",
                        str(args.workers),
                        "--train-window",
                        str(args.train_window),
                        "--window-overlap",
                        str(args.window_overlap),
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
                        "--kobs",
                        str(kobs),
                    ]
                    + (["--fixed-steps"] if fixed_steps else [])
                    + (["--resume"] if args.resume and (folder / "latest.pt").is_file() else [])
                    + (
                        ["--init-checkpoint", str(args.init_checkpoint)]
                        if args.init_checkpoint
                        else []
                    )
                    + plm_args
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
                    + plm_args
                    + common,
                    stdout=out,
                    check=True,
                )
            if args.lt30_eval:
                with (folder / "test_lt30.jsonl").open("w") as out_lt30:
                    subprocess.run(
                        cmd
                        + [
                            "eval",
                            "--checkpoint",
                            str(folder / "model.pt"),
                            "--nfe",
                            str(args.nfe),
                            "--lt30-only",
                        ]
                        + plm_args
                        + common,
                        stdout=out_lt30,
                        check=True,
                    )
        finally:
            dev_pool.put(dev)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        for _ in pool.map(run_job, jobs):
            pass


if __name__ == "__main__":
    main()
