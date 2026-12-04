import argparse
import hashlib
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .data import demo, load, manifest
from .engine import evaluate
from .legacy import LegacyPosterior
from .matrix import cells
from .model import Config, EnsemblePosterior
from .probes import run_probe
from .release import release_root
from .training import fit


def resolve(task, suite, cell_id):
    tasks = (1, 2, 3) if task is None else (task,)
    for t in tasks:
        for cell in cells(t, suite):
            if cell_id is None or cell.record()["id"] == cell_id:
                return cell
    raise ValueError(f"Unknown experiment cell {cell_id}")


def infer_surface_dim(rows, cell, explicit_dim, omni=False):
    if explicit_dim > 0 or (
        not omni and cell.context not in {"domain_surface", "sparse_hint"}
    ):
        return explicit_dim
    import numpy as np

    step = max(1, len(rows) // 128)
    for row in rows[::step]:
        with np.load(row["path"], allow_pickle=False) as archive:
            if "dom_surf_feat" in archive and archive["dom_surf_feat"].ndim == 2:
                return int(archive["dom_surf_feat"].shape[1])
    return 0


def save(value, path):
    path = Path(path)
    tmp = path.with_suffix(".writing")
    torch.save(value, tmp)
    tmp.replace(path)


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)


def train(args):
    rows = manifest(args.manifest)
    train_rows = [r for r in rows if r["split"] == "train"]
    if not train_rows:
        raise ValueError("Empty training split")
    omni = getattr(args, "omni", False)
    cell = resolve(
        (2 if getattr(args, "task", None) is None else args.task)
        if omni
        else getattr(args, "task", None),
        args.suite,
        args.cell,
    )
    override = getattr(args, "kobs", None)
    kobs = cell.kobs if override is None else override
    root = release_root(args.manifest)
    if root is not None and not omni:
        relative = Path(args.manifest).resolve().relative_to(root)
        if relative.parts[0] == "task3_atlas_replicate_roles":
            if (
                not getattr(args, "fixed_steps", False)
                or relative.name
                not in {f"manifest_k{kobs}.csv", f"manifest_40pct_k{kobs}.csv"}
            ):
                raise ValueError(
                    "ATLAS pairs require fixed steps and the matching observation manifest"
                )
    init_ckpt = getattr(args, "init_checkpoint", None)
    prev = (
        torch.load(init_ckpt, map_location=args.device, weights_only=True)
        if init_ckpt is not None
        else None
    )
    surface_dim = infer_surface_dim(train_rows, cell, args.surface_dim, omni=omni)
    if surface_dim == 0 and prev is not None:
        surface_dim = int(prev.get("config", {}).get("surface_dim", 0))
    plm_dim = getattr(args, "plm_dim", 0)
    plm_cache = getattr(args, "plm_cache", None)
    if plm_dim == 0 and plm_cache is not None:
        from .plm import infer_plm_dim

        plm_dim = infer_plm_dim(plm_cache)
    if plm_dim == 0 and prev is not None and plm_cache is not None:
        plm_dim = int(prev.get("config", {}).get("plm_dim", 0))
    cfg = Config(
        width=args.width,
        core=cell.core,
        loops=cell.loops,
        mixer=cell.mixer,
        prior=cell.prior,
        level=cell.level,
        communicate=cell.topology == "C",
        physics=cell.physics,
        surface_dim=surface_dim,
        sequence=("BFN" if cell.sequence == "fixed" else cell.sequence)
        if omni
        else cell.sequence,
        backbone=cell.backbone or omni or getattr(args, "backbone_stage0", False),
        plm_dim=plm_dim,
    )
    seed_all(args.seed)
    import os
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
            dist.init_process_group(backend="nccl")
        else:
            dist.init_process_group(backend="gloo")
    model = EnsemblePosterior(cfg).to(args.device)
    if prev is not None:
        own = model.state_dict()
        compat = {
            k: v
            for k, v in prev["model"].items()
            if k in own and own[k].shape == v.shape
        }
        model.load_state_dict(compat, strict=False)
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=getattr(args, "resume", False))
    if world_size > 1:
        dist.barrier()
    config = {
        "cell": cell.record(),
        "config": asdict(cfg),
        "seed": args.seed,
        "kobs": kobs,
        "data_release": None if root is None else root.name,
        "init_checkpoint": None if init_ckpt is None else str(init_ckpt),
        "slots": args.slots,
        "steps": args.steps,
        "world_size": world_size,
        "parameters": sum(p.numel() for p in model.parameters()),
        "lr": args.lr,
        "device": str(args.device),
        "torch_version": str(torch.__version__),
    }
    if rank == 0:
        (out / "run.json").write_text(json.dumps(config, indent=2))
    try:
        fit(
            model,
            train_rows,
            [r for r in rows if r["split"] == "valid"],
            args,
            config,
            save,
        )
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def restored(args):
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    cfg = Config(**state["config"])
    if getattr(args, "loops", None):
        cfg = replace(cfg, loops=args.loops)
    cls = (
        EnsemblePosterior
        if state.get("architecture_version", 1) == 2
        else LegacyPosterior
    )
    model = cls(cfg).to(args.device)
    model.load_state_dict(state["model"])
    return model.eval(), state


def main():
    p = argparse.ArgumentParser("rouseatlas")
    sub = p.add_subparsers(dest="cmd", required=True)
    matrix = sub.add_parser("matrix")
    matrix.add_argument("--task", type=int, choices=(1, 2, 3), default=1)
    matrix.add_argument("--suite", choices=("controlled", "full"), default="controlled")
    batch_score = sub.add_parser("score-matrix")
    batch_score.add_argument("--manifest", required=True)
    audit = sub.add_parser("score")
    audit.add_argument("archive")
    cmp = sub.add_parser("compare")
    cmp.add_argument("first")
    cmp.add_argument("second")
    cmp.add_argument("--metric", required=True)
    cmp.add_argument("--tolerance", type=float, default=0.05)
    d = sub.add_parser("demo")
    d.add_argument("folder")
    d.add_argument("--task", type=int, choices=(1, 2, 3), default=1)
    tr = sub.add_parser("train")
    tr.add_argument("--task", type=int, choices=(1, 2, 3))
    tr.add_argument("--surface-dim", type=int, default=0)
    tr.add_argument("--grad-accum", type=int, default=16)
    tr.add_argument("--workers", type=int, default=2)
    tr.add_argument("--train-window", type=int, default=0, help="Opt-in local training window; 0 keeps full chain")
    tr.add_argument("--window-overlap", type=int, default=128)
    tr.add_argument("--warmup-steps", type=int, default=10)
    tr.add_argument("--valid-every", type=int, default=50)
    tr.add_argument("--patience", type=int, default=5)
    tr.add_argument("--steps", type=int, default=100)
    tr.add_argument("--fixed-steps", action="store_true")
    tr.add_argument("--kobs", type=int, choices=(0, 1, 4, 8, 16, 64))
    tr.add_argument("--backbone-stage0", action="store_true")
    tr.add_argument("--omni", action="store_true")
    tr.add_argument("--init-checkpoint", type=Path)
    tr.add_argument("--resume", action="store_true", help="Restore latest optimizer checkpoint in --out")
    tr.add_argument("--plm-cache", type=Path)
    tr.add_argument("--plm-dim", type=int, default=0)
    tr.add_argument("--suite", choices=("controlled", "full"), default="controlled")
    tr.add_argument("--cell")
    tr.add_argument("--width", type=int, default=64)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--out", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--split", choices=("valid", "test"), default="test")
    ev.add_argument("--nfe", type=int, default=32)
    ev.add_argument("--loops", type=int)
    ev.add_argument("--task", type=int, choices=(1, 2, 3))
    ev.add_argument("--dump-dir", type=Path)
    ev.add_argument("--plm-cache", type=Path)
    ev.add_argument("--lt30-only", action="store_true")
    pr = sub.add_parser("probe")
    pr.add_argument(
        "--task", choices=("albatross", "joint_protected_v1"), required=True
    )
    pr.add_argument("--prior", type=float)
    pr.add_argument("--patience", type=int, default=10)
    pr.add_argument("--epochs", type=int, default=100)
    pr.add_argument("--plm-cache", type=Path)
    pr.add_argument("--lt30-only", action="store_true")
    pr.add_argument("--out", required=True)
    for parser in (ev, pr):
        parser.add_argument("--checkpoint", required=True)
    for parser in (ev, tr, pr):
        parser.add_argument("--manifest", required=True)
        parser.add_argument("--seed", type=int, default=2026)
        parser.add_argument("--slots", type=int, default=8)
        parser.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
    args = p.parse_args()
    for field in (
        "slots",
        "steps",
        "epochs",
        "width",
        "loops",
        "grad_accum",
        "valid_every",
        "patience",
    ):
        value = getattr(args, field, None)
        if value is not None and value < 1:
            p.error(f"{field} must be positive")
    if args.cmd == "train" and (args.train_window < 0 or args.window_overlap < 0):
        p.error("train-window and window-overlap must be nonnegative")
    if args.cmd == "train" and (args.workers < 0 or args.warmup_steps < 0):
        p.error("workers and warmup steps must be nonnegative")
    if args.cmd == "matrix":
        for c in cells(args.task, args.suite):
            print(json.dumps(c.record()))
    elif args.cmd == "score-matrix":
        from .audit import score_matrix

        for row in score_matrix(args.manifest):
            print(json.dumps(row))
    elif args.cmd == "score":
        from .audit import score_archive

        print(json.dumps(score_archive(args.archive)))
    elif args.cmd == "compare":
        from .audit import compare

        print(json.dumps(compare(args.first, args.second, args.metric, args.tolerance)))
    elif args.cmd == "demo":
        demo(args.folder, task=args.task)
    elif args.cmd == "train":
        train(args)
    else:
        seed_all(args.seed)
        model, state = restored(args)
        rows = manifest(args.manifest)
        eff_plm_cache = getattr(args, "plm_cache", None)
        if eff_plm_cache is None and state.get("plm_cache"):
            candidate = Path(state["plm_cache"])
            if candidate.is_dir():
                eff_plm_cache = candidate
        if getattr(model.cfg, "plm_dim", 0) > 0 and eff_plm_cache is None:
            raise ValueError("Checkpoint uses plm_dim > 0; pass --plm-cache")
        if args.cmd == "probe":
            if args.task == "joint_protected_v1" and (
                args.prior is None or not 0 < args.prior < 1
            ):
                p.error("Supply --prior from an external estimate for nnPU")
            head, result = run_probe(
                model,
                rows,
                args.task,
                args.prior,
                state["kobs"],
                args.slots,
                args.epochs,
                args.seed,
                args.patience,
                plm_cache=eff_plm_cache,
                lt30_only=args.lt30_only,
            )
            save({"head": head.state_dict(), "metrics": result}, args.out)
            print(json.dumps(result))
        else:
            root = release_root(args.manifest)
            manifest_hash = hashlib.sha256(
                Path(args.manifest).read_bytes()
            ).hexdigest()
            is_omni = bool(state.get("omni", False))
            if (
                root is not None
                and not is_omni
                and (
                    state.get("data_release") != root.name
                    or state["split_hash"] != manifest_hash
                )
            ):
                raise ValueError(
                    "V4.5 evaluation requires the same verified manifest as the checkpoint"
                )
            selected = [r for r in rows if r["split"] == args.split]
            if set(state["training_groups"]) & {r["group"] for r in selected}:
                raise ValueError("Evaluation group seen during pretraining")
            if args.lt30_only:
                selected = [
                    r
                    for r in selected
                    if str(r.get("lt30_to_train", "")).lower() in {"true", "1"}
                ]
            if not selected:
                raise ValueError("Empty evaluation split")
            eff_split_hash = (
                hashlib.sha256(f"{manifest_hash}:lt30".encode()).hexdigest()
                if args.lt30_only
                else manifest_hash
            )
            task = (
                args.task
                if getattr(args, "task", None) is not None
                else (0 if is_omni else state["cell"].get("task", 1))
            )
            base_ctx = state["cell"].get("context", "free")
            topology = state["cell"].get("topology", "C")
            if args.dump_dir is not None:
                args.dump_dir.mkdir(parents=True, exist_ok=True)
            for i, row in enumerate(selected):
                seed_all(args.seed + i)
                s = load(row["path"], args.device, task=task)
                eff_kobs = (
                    min(state["kobs"], int((s["role"] == 0).sum().item()))
                    if (is_omni or bool(s.get("variable_kobs", False)))
                    else state["kobs"]
                )
                context_mode = (
                    (
                        ("domain_surface" if "dom_surf_feat" in s else "domain_ca")
                        if (s["region_id"] > 0).any()
                        else "free"
                    )
                    if (is_omni and base_ctx == "free")
                    else base_ctx
                )
                dump_path = (
                    None
                    if args.dump_dir is None
                    else (args.dump_dir / row["path"].name)
                )
                metrics = evaluate(
                    model,
                    s,
                    eff_kobs,
                    args.slots,
                    args.nfe,
                    args.seed + i,
                    context_mode=context_mode,
                    topology=topology,
                    dump_archive=dump_path,
                    cell_id=state["cell"]["id"],
                    plm_cache=eff_plm_cache,
                )
                payload = [
                    state["train_schedule"],
                    args.seed + i,
                    s["frame_id"].tolist(),
                    s["role"].tolist(),
                ]
                stamp = {
                    "cell_id": state["cell"]["id"],
                    "task": task,
                    "length": int(len(s["seq_target"])),
                    "split_hash": eff_split_hash,
                    "lt30_only": bool(args.lt30_only),
                    "seed": args.seed,
                    "train_tokens": state["train_tokens"],
                    "slots": args.slots,
                    "parameter_count": state["parameters"],
                    "frame_manifest_hash": hashlib.sha256(
                        json.dumps(payload).encode()
                    ).hexdigest(),
                    "inference_loops": model.cfg.loops,
                }
                print(
                    json.dumps(
                        dict(
                            file=row["path"].name,
                            group=row["group"],
                            **stamp,
                            **metrics,
                        )
                    )
                )


if __name__ == "__main__":
    main()
