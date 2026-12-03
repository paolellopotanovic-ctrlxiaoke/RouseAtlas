import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .data import demo, load, manifest
from .engine import evaluate, loss
from .matrix import cells
from .model import Config, EnsemblePosterior
from .probes import run_probe


def resolve(task, suite, cell_id):
    for cell in cells(task, suite):
        if cell_id is None or cell.record()["id"] == cell_id:
            return cell
    raise ValueError(f"Unknown experiment cell {cell_id}")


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
    cell = resolve(1, args.suite, args.cell)
    cfg = Config(
        width=args.width,
        core=cell.core,
        loops=cell.loops,
        mixer=cell.mixer,
        prior=cell.prior,
        level=cell.level,
        communicate=cell.topology == "C",
        physics=cell.physics,
    )
    seed_all(args.seed)
    model = EnsemblePosterior(cfg).to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        "cell": cell.record(),
        "config": asdict(cfg),
        "seed": args.seed,
        "kobs": cell.kobs,
        "slots": args.slots,
        "steps": args.steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "lr": args.lr,
        "device": str(args.device),
        "torch_version": str(torch.__version__),
    }
    (out / "run.json").write_text(json.dumps(config, indent=2))
    start = time.monotonic()
    train_tokens = 0
    schedule = hashlib.sha256()
    for step in range(args.steps):
        seed = args.seed + step * 1009
        seed_all(seed)
        row = random.choice(train_rows)
        sample = load(row["path"], args.device)
        train_tokens += sample["seq_target"].numel() * args.slots
        schedule.update(
            json.dumps(
                [
                    row["group"],
                    seed,
                    sample["frame_id"].tolist(),
                    sample["role"].tolist(),
                ]
            ).encode()
        )
        objective = loss(model, sample, cell.kobs, args.slots, seed)
        if not torch.isfinite(objective):
            raise FloatingPointError("Non-finite objective")
        optim.zero_grad()
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        optim.step()
        with (out / "train.jsonl").open("a") as f:
            print(
                json.dumps(
                    {
                        "step": step + 1,
                        "loss": objective.item(),
                        "gradient_norm": norm.item(),
                        "example": row["path"].name,
                        "seed": seed,
                        "elapsed_s": time.monotonic() - start,
                    }
                ),
                file=f,
            )
    config.update(
        training_groups=sorted({r["group"] for r in train_rows}),
        train_tokens=train_tokens,
        train_schedule=schedule.hexdigest(),
        split_hash=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
    )
    (out / "run.json").write_text(json.dumps(config, indent=2))
    save(dict(model=model.state_dict(), **config), out / "model.pt")


def restored(args):
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    cfg = Config(**state["config"])
    if getattr(args, "loops", None):
        cfg = replace(cfg, loops=args.loops)
    model = EnsemblePosterior(cfg).to(args.device)
    model.load_state_dict(state["model"])
    return model.eval(), state


def main():
    p = argparse.ArgumentParser("rouseatlas")
    sub = p.add_subparsers(dest="cmd", required=True)
    matrix = sub.add_parser("matrix")
    matrix.add_argument("--task", type=int, choices=(1, 2, 3), default=1)
    matrix.add_argument("--suite", choices=("controlled", "full"), default="controlled")
    audit = sub.add_parser("score")
    audit.add_argument("archive")
    cmp = sub.add_parser("compare")
    cmp.add_argument("first")
    cmp.add_argument("second")
    cmp.add_argument("--metric", required=True)
    cmp.add_argument("--tolerance", type=float, default=0.05)
    d = sub.add_parser("demo")
    d.add_argument("folder")
    tr = sub.add_parser("train")
    tr.add_argument("--steps", type=int, default=100)
    tr.add_argument("--suite", choices=("controlled", "full"), default="controlled")
    tr.add_argument("--cell")
    tr.add_argument("--width", type=int, default=64)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--out", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--split", choices=("valid", "test"), default="test")
    ev.add_argument("--nfe", type=int, default=32)
    ev.add_argument("--loops", type=int)
    pr = sub.add_parser("probe")
    pr.add_argument(
        "--task", choices=("albatross", "joint_protected_v1"), required=True
    )
    pr.add_argument("--prior", type=float)
    pr.add_argument("--epochs", type=int, default=100)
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
    for field in ("slots", "steps", "epochs", "width", "loops"):
        value = getattr(args, field, None)
        if value is not None and value < 1:
            p.error(f"{field} must be positive")
    if args.cmd == "matrix":
        for c in cells(args.task, args.suite):
            print(json.dumps(c.record()))
    elif args.cmd == "score":
        from .audit import score_archive

        print(json.dumps(score_archive(args.archive)))
    elif args.cmd == "compare":
        from .audit import compare

        print(json.dumps(compare(args.first, args.second, args.metric, args.tolerance)))
    elif args.cmd == "demo":
        demo(args.folder)
    elif args.cmd == "train":
        train(args)
    else:
        seed_all(args.seed)
        model, state = restored(args)
        rows = manifest(args.manifest)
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
            )
            save({"head": head.state_dict(), "metrics": result}, args.out)
            print(json.dumps(result))
        else:
            selected = [r for r in rows if r["split"] == args.split]
            if set(state["training_groups"]) & {r["group"] for r in selected}:
                raise ValueError("Evaluation group seen during pretraining")
            if not selected:
                raise ValueError("Empty evaluation split")
            for i, row in enumerate(selected):
                seed_all(args.seed + i)
                s = load(row["path"], args.device)
                metrics = evaluate(
                    model, s, state["kobs"], args.slots, args.nfe, args.seed + i
                )
                payload = [
                    state["train_schedule"],
                    args.seed + i,
                    s["frame_id"].tolist(),
                    s["role"].tolist(),
                ]
                split_hash = hashlib.sha256(
                    Path(args.manifest).read_bytes()
                ).hexdigest()
                stamp = {
                    "cell_id": state["cell"]["id"],
                    "task": 1,
                    "split_hash": split_hash,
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
